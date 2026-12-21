# SPDX-License-Identifier: Apache-2.0
"""Owner-thread request queue."""
from copy import deepcopy
from dataclasses import dataclass,field
import math
import os
import queue
import threading
import time
from types import MappingProxyType
from ars.base.contracts.protocol.bus import HOST_CHANNELS, Frame, Grant, Refusal, Sample, split_display
from ars.base.contracts.protocol.wire import encode_value

# Command classes (bus plan D-B4: strict FIFO; a class only selects the counters). call() is 'legacy'.
COMMAND_CLASSES=('control','edit','lifecycle','query','legacy')
# Latency histograms: log2 microseconds. Bucket 0 is < 1 us, bucket b holds [2**(b-1), 2**b) us, the last is open.
HISTOGRAM_BUCKETS=16
QUEUE_WAIT_S = float(os.environ.get('ARS_BUS_QUEUE_WAIT_S', 30))
REPLY_WINDOW_S = 30.
STATS_SCHEMA='ars.bus-stats.v2'
# Debug check that nobody changes a sample after publishing it (publish takes ownership, readers share it).
FREEZE_CHECK_ENV='ARS_BUS_FREEZE_CHECK'


def _bucket(ns):
    return min(HISTOGRAM_BUCKETS-1,(max(ns,0)//1000).bit_length())


def _command_counters():
    return {'queued':0,'inline':0,'serviced':0,'errors':0,'queue_expired':0,'running_replies':0,'closed':0,
            'queue_us_log2':[0]*HISTOGRAM_BUCKETS,'service_us_log2':[0]*HISTOGRAM_BUCKETS}


class QueueExpired(RuntimeError):
    outcome = 'not_executed'


class BusClosed(RuntimeError):
    terminal = True

    def __init__(self, message, *, outcome='not_executed'):
        super().__init__(message)
        self.outcome = outcome


@dataclass
class _Request:
    fn: object
    args: tuple
    kwargs: dict
    done: threading.Event=field(default_factory=threading.Event)
    state: str='queued'
    result: object=None
    error: BaseException|None=None
    counters: dict|None=None
    enqueued_ns: int=0
    started: float=0.
    body: object=None
    wait_for_completion: bool=False


class SimBus:
    def __init__(self,*,queue_wait_s=QUEUE_WAIT_S,reply_window_s=REPLY_WINDOW_S,freeze_check=None):
        if not math.isfinite(queue_wait_s) or queue_wait_s<=0:raise ValueError('positive finite timeout required')
        self.queue_wait_s=queue_wait_s
        self.reply_window_s=reply_window_s
        self._requests={}
        self._progress=0
        self._progress_at=time.monotonic()
        self._queue=queue.Queue()
        self._condition=threading.Condition()
        self._closed=False
        self.owner_thread=None
        self._snapshot={'generation':0,'step':0,'time_s':0.}
        self._delta = self._snapshot
        self._published=0  # increments on every publish, including command-only changes while paused
        # Publication counters share the sample lock.
        self._published_ns=time.perf_counter_ns()
        self._state={'published':0,'readbacks':0,'reads':0,'coalesced':0,'encodes':0,'encoded_bytes':0,
                     'encode_cache_hits':0,'read_age_us_log2':[0]*HISTOGRAM_BUCKETS}
        # Encode once: the newest sample's wire JSON, built by the first reader of a sequence and shared by the others.
        self._encoded=(0,None,None)
        self._encode_lock=threading.Lock()
        self._frame=(0,None)
        self._frame_lock=threading.Lock()
        self._subscriptions=0
        self._freeze_check=os.environ.get(FREEZE_CHECK_ENV)=='1' if freeze_check is None else bool(freeze_check)
        self._frozen=None  # (sample, its encoding at publish) while the freeze check is on
        self._commands={name:_command_counters() for name in COMMAND_CLASSES}

    def _owner(self):
        identity=threading.get_ident()
        with self._condition:
            if self.owner_thread is None:self.owner_thread=identity
            if self.owner_thread!=identity:raise RuntimeError('bus pump/publish must stay on the owner thread')

    def call(self,fn,*args,request_id=None,**kwargs):
        return self._call('legacy',fn,args,kwargs,request_id)

    def call_as(self,command_class,fn,*args,request_id=None,requests=None,request_body=None,wait_for_completion=False,**kwargs):
        """call() counted under `command_class` (COMMAND_CLASSES); FIFO order. wait_for_completion waits for the owner or bus close without a queue or reply deadline."""
        if command_class not in self._commands:raise ValueError(f'unknown command class {command_class!r}')
        return self._call(command_class,fn,args,kwargs,request_id,requests,request_body,wait_for_completion)

    def _call(self,command_class,fn,args,kwargs,request_id=None,requests=None,request_body=None,wait_for_completion=False):
        requests=self._requests if requests is None else requests
        counters=self._commands[command_class]
        with self._condition:
            if self._closed:
                counters['closed']+=1
                raise BusClosed('simulation bus closed',outcome='not_executed')
            inline=self.owner_thread==threading.get_ident()
            if inline:counters['inline']+=1
            elif request_id in requests:
                request=requests[request_id]
                if request.body != request_body:raise ValueError('request_id reused with different content')
            else:
                request=_Request(fn,args,kwargs,body=request_body,counters=counters,enqueued_ns=time.perf_counter_ns(),
                                 wait_for_completion=wait_for_completion)
                if request_id is not None:requests[request_id]=request
                counters['queued']+=1
                self._queue.put(request)
        if inline:
            started=time.perf_counter_ns()
            try:return fn(*args,**kwargs)
            finally:
                with self._condition:counters['service_us_log2'][_bucket(time.perf_counter_ns()-started)]+=1
        reply_due = time.monotonic() + self.reply_window_s
        with self._condition:
            while not request.done.is_set():
                if self._closed:raise BusClosed('simulation bus closed',outcome='interrupted' if request.state == 'running' else 'not_executed')
                if request.wait_for_completion:
                    remaining = None
                elif request.state == 'queued':
                    remaining = self.queue_wait_s - (time.perf_counter_ns()-request.enqueued_ns)/1e9
                    if remaining <= 0:
                        self._expire(request)
                        break
                elif request_id is None:
                    remaining = None
                else:
                    remaining = reply_due - time.monotonic()
                    if remaining <= 0:
                        counters['running_replies'] += 1
                        return dict(status='RUNNING', request_id=request_id, running_s=time.monotonic()-request.started,
                                    progress=self._progress)
                self._condition.wait(remaining)
            if requests.get(request_id) is request:
                del requests[request_id]
            if request.error is not None:raise request.error
            return request.result

    def progress(self):
        self._progress += 1
        self._progress_at = time.monotonic()

    def _expire(self, request):
        request.state = 'cancelled'
        request.error = QueueExpired('queue deadline elapsed')
        request.done.set()
        request.counters['queue_expired'] += 1
        self._condition.notify_all()

    def _take_request(self):
        with self._condition:
            while not self._queue.empty():
                item = self._queue.get_nowait()
                if item.state == 'queued' and not item.wait_for_completion and time.perf_counter_ns()-item.enqueued_ns >= self.queue_wait_s*1e9:
                    self._expire(item)
                if item.state != 'cancelled':
                    item.started = time.monotonic()
                    item.state = 'running'
                    self._condition.notify_all()
                    start = time.perf_counter_ns()
                    if item.counters is not None:
                        item.counters['queue_us_log2'][_bucket(start-item.enqueued_ns)] += 1
                    return item, start

    def pump(self, *, budget=64):
        self._owner()
        if type(budget) is not int or budget < 1:
            raise ValueError('positive pump budget required')
        for completed in range(budget):
            pending = self._take_request()
            if pending is None:
                self.progress()
                return completed
            item, start = pending
            try:
                item.result = item.fn(*item.args, **item.kwargs)
            except Exception as error:
                item.error = error
            except BaseException:
                item.error = BusClosed('owner interrupted', outcome='interrupted')
                self.close()
                raise
            finally:
                with self._condition:
                    item.state = 'done'
                    item.done.set()
                    self._condition.notify_all()
                    self.progress()
                    stats = item.counters
                    if stats is not None:
                        stats['serviced'] += 1
                        stats['errors'] += int(item.error is not None)
                        stats['service_us_log2'][_bucket(time.perf_counter_ns()-start)] += 1
        return budget

    def _read(self,after=None):
        # Caller holds the lock: one reader fetch of the newest sample; samples it skipped since `after` coalesced.
        self._state['reads']+=1
        if after:self._state['coalesced']+=max(self._published-after-1,0)
        self._state['read_age_us_log2'][_bucket(time.perf_counter_ns()-self._published_ns)]+=1

    @property
    def snapshot(self):
        with self._condition:
            self._read()
            return deepcopy(self._snapshot)

    @property
    def closed(self):
        with self._condition:return self._closed

    def _check_frozen(self):
        if self._frozen is not None and encode_value(self._frozen[0])!=self._frozen[1]:
            raise RuntimeError('a published bus sample was changed after publish (publish takes ownership)')

    def publish(self,snapshot,*,readback=True):
        """Publish the newest state sample, taking ownership: neither the publisher nor a reader may change it later
        (readers of `snapshot`/`wait_for_*` get copies; `encoded` readers share one encoding).
        `readback` False counts a sample that reused data already read back."""
        self._owner()
        if not isinstance(snapshot,dict) or any(type(snapshot.get(k)) is not int or snapshot[k]<0 for k in ('generation','step')):raise ValueError('snapshot requires nonnegative generation/step')
        if self._freeze_check:
            self._check_frozen()
            self._frozen=(snapshot,encode_value(snapshot))
        with self._condition:
            if self._closed:raise BusClosed('cannot publish after close',outcome='not_executed')
            self._delta = snapshot
            if 'surface_state' in snapshot and snapshot['generation'] == self._snapshot['generation']:
                previous = self._snapshot.get('surface_state', {})
                rows = {}
                for name, row in snapshot['surface_state'].items():
                    if name in previous and row['revision'] == previous[name]['revision']:
                        rows[name] = {k: v for k, v in row.items() if k != 'mask'}
                    else:
                        rows[name] = row
                self._delta = dict(snapshot, surface_state=rows)
            self.progress()
            self._snapshot=snapshot;self._published+=1
            self._published_ns=time.perf_counter_ns()
            self._state['published']+=1;self._state['readbacks']+=bool(readback)
            self._condition.notify_all()

    @property
    def published(self):
        with self._condition:return self._published

    def _sample_after(self, after):
        # A new or coalescing reader needs the full mask at the selected frame.
        return self._delta if after == self._published - 1 and after else self._snapshot

    def wait_for_publish(self,*,after,timeout):
        """(sequence, snapshot copy) of the newest publish once its sequence exceeds ``after``; None at the deadline.

        Readers that skip intermediate publishes always get the newest one, so a slow consumer coalesces."""
        if type(after) is not int or after<0:raise ValueError('after must be a nonnegative integer')
        if not math.isfinite(timeout) or timeout<0:raise ValueError('invalid timeout')
        deadline=time.monotonic()+timeout
        with self._condition:
            while self._published<=after:
                if self._closed:raise BusClosed('simulation bus closed while waiting',outcome='not_executed')
                remaining=deadline-time.monotonic()
                if remaining<=0:return None
                self._condition.wait(remaining)
            self._read(after)
            return self._published,deepcopy(self._sample_after(after))

    def encoded(self,*,after=None,timeout=0.):
        """(sequence, wire JSON bytes) of the newest sample: encoded once per sequence (base.contracts.protocol.wire.encode_value)
        and shared by every reader, to splice with base.contracts.protocol.wire.RawJSON. With `after`, waits like wait_for_publish
        until the sequence exceeds it and returns None at the deadline."""
        if after is not None and (type(after) is not int or after<0):raise ValueError('after must be a nonnegative integer')
        if not math.isfinite(timeout) or timeout<0:raise ValueError('invalid timeout')
        deadline=time.monotonic()+timeout
        with self._condition:
            while after is not None and self._published<=after:
                if self._closed:raise BusClosed('simulation bus closed while waiting',outcome='not_executed')
                remaining=deadline-time.monotonic()
                if remaining<=0:return None
                self._condition.wait(remaining)
            self._read(after)
            sequence,sample=self._published,self._sample_after(after)
            delta = sample is not self._snapshot
        # Outside the bus lock: the owner never waits for an encode. One encoder per sequence; later readers hit.
        with self._encode_lock:
            cached_sequence,cached_delta,data=self._encoded
            if cached_sequence==sequence and cached_delta==delta and data is not None:
                hit=True
            else:
                hit=False
                data=encode_value(sample)
                if sequence>=cached_sequence:self._encoded=(sequence,delta,data)
        with self._condition:
            if hit:self._state['encode_cache_hits']+=1
            else:self._state['encodes']+=1;self._state['encoded_bytes']+=len(data)
        return sequence,data

    def _samples(self,sequence,sample,produced_ns):
        with self._frame_lock:
            cached_sample,data=self._frame
            if cached_sample != (sequence, id(sample)) or data is None:
                data=split_display(sample,seq=sequence,produced_ns=produced_ns)
                self._frame=((sequence, id(sample)),data)
            return data

    def specs(self):
        return HOST_CHANNELS

    def subscribe(self,needs,*,consumer):
        if not isinstance(consumer,str) or not consumer:raise ValueError('non-empty consumer required')
        specs={spec.name:spec for spec in self.specs()}
        seen=set();grants=[];refusals=[];fields={}
        for need in needs:
            if need.channel in seen:raise ValueError(f'duplicate channel {need.channel!r}')
            seen.add(need.channel)
            spec=specs.get(need.channel)
            if spec is None:code,detail='UNKNOWN_CHANNEL','no such channel'
            elif spec.version not in need.versions:code,detail='VERSION_UNSUPPORTED','channel version not requested'
            elif need.fields is not None and not need.fields.issubset(spec.fields):code,detail='FIELD_UNKNOWN','unknown channel field'
            elif need.device!='host':code,detail='DEVICE_UNSUPPORTED','only host is supported'
            elif need.mode!='latest':code,detail='MODE_UNSUPPORTED','only latest is supported'
            else:
                grants.append(Grant(need.channel,spec.version,'host','latest'))
                fields[need.channel]=need.fields
                continue
            refusals.append(Refusal(need.channel,code,detail))
        with self._condition:self._subscriptions+=1
        return Subscription(self,consumer,tuple(grants),tuple(refusals),fields)

    def wait_for_step(self,*,after,generation=None,timeout=None):
        seconds=self.queue_wait_s if timeout is None else timeout
        if not math.isfinite(seconds) or seconds<0:raise ValueError('invalid timeout')
        deadline=time.monotonic()+seconds
        with self._condition:
            while True:
                snapshot=self._snapshot
                newer=snapshot['step']>after if generation is None else (snapshot['generation'],snapshot['step'])>(generation,after)
                if newer:
                    self._read()
                    return deepcopy(snapshot)
                if self._closed:raise BusClosed('simulation bus closed while waiting',outcome='not_executed')
                remaining=deadline-time.monotonic()
                if remaining<=0:raise QueueExpired('no newer snapshot before deadline')
                self._condition.wait(remaining)

    def stats(self):
        """Counters since construction (ars.bus-stats.v2): the state channel and each command class. Any thread."""
        with self._condition:
            return {'schema':STATS_SCHEMA,'closed':self._closed,'histogram':'log2_us','subscriptions':self._subscriptions,
                    'progress':self._progress,'progress_age_s':time.monotonic()-self._progress_at,
                    'channels':{'state':deepcopy(self._state)},'commands':deepcopy(self._commands)}

    def close(self):
        with self._condition:
            self._closed = True
            while not self._queue.empty():
                item = self._queue.get_nowait()
                item.error = BusClosed('simulation bus closed', outcome='not_executed')
                item.state = 'cancelled'
                item.done.set()
                if item.counters is not None:
                    item.counters['closed'] += 1
            self._condition.notify_all()


class Subscription:
    def __init__(self,bus,consumer,grants,refusals,fields):
        self._bus=bus
        self.consumer=consumer
        self.grants=grants
        self.refusals=refusals
        self._fields=fields
        self._closed=False

    def latest(self,*,after,timeout):
        if after is not None and (type(after) is not int or after<0):raise ValueError('after must be a nonnegative integer')
        if not math.isfinite(timeout) or timeout<0:raise ValueError('invalid timeout')
        deadline=time.monotonic()+timeout
        bus=self._bus
        with bus._condition:
            while True:
                if self._closed:raise BusClosed('subscription closed',outcome='not_executed')
                if bus._closed:raise BusClosed('simulation bus closed while waiting',outcome='not_executed')
                if after is None or bus._published>after:break
                remaining=deadline-time.monotonic()
                if remaining<=0:return None
                bus._condition.wait(remaining)
            bus._read(after)
            sequence,sample,produced_ns=bus._published,bus._sample_after(after),bus._published_ns
        samples=bus._samples(sequence,sample,produced_ns)
        result={}
        for grant in self.grants:
            if grant.channel in samples:
                item=samples[grant.channel]
                fields=self._fields[grant.channel]
                payload=item.payload if fields is None else {k:v for k,v in item.payload.items() if k in fields}
                result[grant.channel]=Sample(item.header,MappingProxyType(payload))
        return Frame(sequence,result)

    def close(self):
        with self._bus._condition:
            if not self._closed:
                self._closed=True
                self._bus._subscriptions-=1
                self._bus._condition.notify_all()
