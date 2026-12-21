import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {playwrightModule, readTarget} from './browser/harness.mjs';

test('ARS_PLAYWRIGHT_MODULE wins; PLAYWRIGHT_MODULE is a deprecated fallback; default playwright', () => {
  const notices = [], warn = message => notices.push(message);
  assert.equal(playwrightModule({ARS_PLAYWRIGHT_MODULE: 'pw-a', PLAYWRIGHT_MODULE: 'pw-b'}, warn), 'pw-a');
  assert.deepEqual(notices, []);
  assert.equal(playwrightModule({PLAYWRIGHT_MODULE: 'pw-b'}, warn), 'pw-b');
  assert.equal(notices.length, 1);
  assert.match(notices[0], /ARS_PLAYWRIGHT_MODULE/);
  assert.equal(playwrightModule({}, warn), 'playwright');
  assert.equal(notices.length, 1);
});

test('relative module paths resolve from tests/editor, URLs and package names pass through', () => {
  assert.equal(playwrightModule({ARS_PLAYWRIGHT_MODULE: './x/pw.mjs'}), new URL('./x/pw.mjs', import.meta.url).href);
  assert.equal(playwrightModule({ARS_PLAYWRIGHT_MODULE: 'file:///C:/pw/index.mjs'}), 'file:///C:/pw/index.mjs');
  assert.equal(playwrightModule({ARS_PLAYWRIGHT_MODULE: 'playwright-core'}), 'playwright-core');
});

test('readTarget takes a URL or an editor-ready.json path', () => {
  assert.deepEqual(readTarget('http://127.0.0.1:8090/?token=x'), {url: 'http://127.0.0.1:8090/?token=x'});
  const dir = fs.mkdtempSync(path.join(process.env.ARS_TEST_TMP || os.tmpdir(), 'harness-')), file = path.join(dir, 'editor-ready.json');
  try {
    fs.writeFileSync(file, JSON.stringify({url: 'http://127.0.0.1:8090/', pid: 7}));
    assert.deepEqual(readTarget(file), {url: 'http://127.0.0.1:8090/', pid: 7});
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  assert.throws(() => readTarget(undefined), /editor-ready\.json path or an editor URL/);
});
