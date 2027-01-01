// What the Sheets page says about a run that is under way, and about one that is over.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bannerLine, doingNow, overHtml, place, secondsLeft, sheetState, stamp, whyNot } from '../web/studio/sheet-progress.js';

const NOW = 1_800_000_000;
const step = (id, status, usual_s, more = {}) => ({ id, title: { draft: 'Draft', final: 'Full size', maps: 'Normals and depth' }[id], status, usual_s, began: null, took_s: null, note: '', tries: [], ...more });
const bad = (n, failed) => ({ n, part: 1, parts: 1, ok: false, checks: 72, bad: failed.length, failed, at: NOW - 30 });
const turned = (field) => ({ id: 'turned', title: 'Turned as far as asked', meaning: `${field}: the view is 19 degrees from what was asked.`, field });
const job = (more = {}) => ({
  status: 'running', spent_usd: 0.1, most_usd: 3,
  now: { text: 'Drawing', began: NOW - 30, usual_s: 120, try: 2, tries: 3, part: 1, parts: 1 },
  items: [
    { view: 'body', label: 'Body and head', status: 'running', steps: [step('draft', 'done', 20, { took_s: 25 }), step('final', 'running', 150, { began: NOW - 200, tries: [bad(1, [turned('front'), turned('back')])] }), step('maps', 'waiting', 260)] },
    { view: 'hair', label: 'Head with hair', status: 'queued', steps: [step('draft', 'waiting', 20), step('final', 'waiting', 150)] },
  ],
  ...more,
});

test('the same fault in several views is said once', () => {
  assert.equal(whyNot(bad(1, [turned('front'), turned('back')])), '2 of 72 checks failed. Front: the view is 19 degrees from what was asked. The same in 1 other view.');
  const lamp = { id: 'lamp', title: 'No lamp from one side', meaning: 'one side is brighter' };
  const sharp = { id: 'sharp', title: 'Sharp', meaning: 'soft' };
  assert.match(whyNot(bad(1, [turned('front'), lamp, sharp])), /One side is brighter\. Also failed: “Sharp”\.$/);
});

test('a try, its clock and what is left are said', () => {
  const j = job();
  assert.equal(place(j), 'Full size, try 2 of 3');
  assert.deepEqual([doingNow(j, NOW).text, doingNow(j, NOW).share, doingNow(j, NOW).late], ['Drawing', 0.25, false]);
  assert.equal(secondsLeft(j, NOW), 120 + 260 + 20 + 150, 'a new try takes the whole time again');
  assert.equal(bannerLine(j, NOW), 'Body and head, full size, try 2 of 3 · Drawing 0:30 of about 2:00 · sheet 1 of 2 · about 9 min left');
  assert.ok(doingNow(j, NOW + 400).late);
});

test('waiting for this Mac is not called drawing', () => {
  const d = doingNow(job({ now: { text: 'Checking', held: true, began: NOW - 5 } }), NOW);
  assert.match(d.text, /^Checking: waiting for room on this Mac$/);
  assert.ok(d.why);
});

test('every sheet says what it waits for', () => {
  const body = { id: 'body', number: 1, title: 'Body and head', runs: [], needs: [], accepted: null, stale: false };
  const hair = { id: 'hair', number: 2, title: 'Head with hair', runs: [], needs: ['body'], waits_for: 'Accept “Body and head” first.', accepted: null, stale: false };
  const say = (s, j) => sheetState(s, j, [body, hair]).slice(0, 2);
  assert.deepEqual(say(body, job()), ['live', 'Full size, try 2']);
  assert.deepEqual(say(hair, job()), ['', 'Next']);
  assert.deepEqual(say(hair, null), ['', 'After 1']);
  assert.deepEqual(say({ ...body, accepted: 'a', stale: true, stale_why: 'casting' }, null), ['warn', 'Earlier casting']);
  assert.deepEqual(say({ ...body, accepted: 'a', stale: true, stale_why: 'Hair' }, null), ['warn', 'To draw again']);
});

test('the end of a run names what is left open and where it broke off', () => {
  const ended = (statuses, more) => job({ status: 'error', now: {}, ended: NOW, progress_detail: 'why', items: statuses.map((status, i) => ({ view: `v${i}`, label: `Sheet ${i}`, status, error: status === 'error' ? 'never passed' : null, steps: [] })), ...more });
  assert.match(overHtml(ended(['done', 'error', 'done'])), /Finished, with something left open.*Sheet 1.*never passed/s);
  const twice = ended(['done', 'error', 'done'], { progress_detail: 'Everything else is done. Still open: Sheet 1: 3 checks failed.' });
  twice.items[1].error = 'Sheet 1: 3 checks failed';
  assert.equal(overHtml(twice).match(/3 checks failed/g).length, 1, 'what is open is said once');
  assert.match(overHtml(ended(['done', 'error', 'queued'])), /Stopped: “Sheet 1” did not work/);
  assert.match(overHtml(ended(['done'], { status: 'done' })), /Finished at/);
});

test('a time of another day carries its day', () => {
  const now = new Date(2027, 0, 1, 7, 0).getTime();
  assert.match(stamp(new Date(2027, 0, 1, 6, 45).toISOString(), now), /^\D?\d?\d[:.]45/);
  assert.match(stamp(new Date(2026, 11, 31, 1, 28).toISOString(), now), /31.*28/);
});
