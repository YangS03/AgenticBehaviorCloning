"""Explicit control-step state recording; no extra simulation owner or video claim."""
from ars.base.project.loading import load_project
from ars.base.records.frames import write_frame


class StepRecorder:
    """Control-step state sampler; use a separate context from command receipts."""
    def __init__(self,execution,context,*,every,steps):
        if type(steps) is not int or steps<0 or type(every) is not int or every<1:raise ValueError('invalid recording steps/cadence')
        self.execution=execution;self.context=context;self.every=every;self.steps=steps
        self.start=execution.step_count
        self.frames=[write_frame(context,0,execution.snapshot())]
        self.measurements=[]

    def sample(self):
        execution=self.execution
        elapsed=execution.step_count-self.start
        if elapsed%self.every==0 or elapsed==self.steps:
            self.frames.append(write_frame(self.context,len(self.frames),execution.snapshot()))
            if execution.config.host is not None or execution.config.fba_coupling is not None:
                from ars.base.records.coupling import write_measurement
                self.measurements.append(write_measurement(self.context,f'coupling-{len(self.frames)-1:08d}.json',execution.coupling_snapshot()))


def record(config_path,context,*,device,steps,every,use_cuda_graph,checkpoints=False):
    if type(steps) is not int or steps<0 or type(every) is not int or every<1:raise ValueError('invalid recording steps/cadence')
    config,origins=load_project(config_path)
    context.write('config.json',{'effective':config.to_dict(),'sources':origins,'sha256':config.sha256})
    from ars.world.scene.compiler import compile_scene
    execution=None;frames=[];measurements=[]
    try:
        execution=compile_scene(config,device=device,use_cuda_graph=use_cuda_graph,cache=context.cache,checkpoints=checkpoints)
        recorder=StepRecorder(execution,context,every=every,steps=steps)
        frames=recorder.frames;measurements=recorder.measurements
        for _ in range(steps):
            execution.step()
            recorder.sample()
        result={'schema':'ars.record.v1',**context.identity(),'status':'COMPLETE','steps':steps,'every':every,
                'frame_count':len(frames),'frames':frames,'coupling_measurements':measurements,'diagnostics':execution.diagnostics()}
        context.write('manifest.json',result)
        return result
    except Exception as exc:
        context.write('failure.json',{'schema':'ars.record.v1',**context.identity(),'status':'INCOMPLETE',
                                    'recorded_frames':len(frames),'frames':frames,'coupling_measurements':measurements,'error':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        if execution is not None:execution.close()
