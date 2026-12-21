// Shared setup for the real-browser scripts (tests/*browser.mjs): which Playwright module to load and
// which editor page to open. A library only; the scripts stay standalone programs.
import fs from 'node:fs';

const TESTS_DIR = new URL('../', import.meta.url);

// ARS_PLAYWRIGHT_MODULE: the module specifier (package name or file:// URL; a ./ or ../ path resolves
// from tests/editor, as it did when each script imported it). PLAYWRIGHT_MODULE is still read during
// the transition, with a one-line notice on stderr. With neither set: the installed `playwright` package.
export function playwrightModule(env = process.env, warn = message => console.warn(message)) {
  let specifier = env.ARS_PLAYWRIGHT_MODULE;
  if (!specifier && env.PLAYWRIGHT_MODULE) {
    warn('PLAYWRIGHT_MODULE is deprecated; set ARS_PLAYWRIGHT_MODULE instead.');
    specifier = env.PLAYWRIGHT_MODULE;
  }
  specifier ||= 'playwright';
  return /^\.\.?\//.test(specifier) ? new URL(specifier, TESTS_DIR).href : specifier;
}

export async function loadChromium(env = process.env) {
  return (await import(playwrightModule(env))).chromium;
}

// The target argument: a full editor URL (returned as {url}) or an editor-ready.json path (the parsed
// file is returned, `url` included).
export function readTarget(argument) {
  if (!argument) throw new Error('missing target: pass an editor-ready.json path or an editor URL');
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(argument)) return {url: argument};
  return JSON.parse(fs.readFileSync(argument, 'utf8'));
}
