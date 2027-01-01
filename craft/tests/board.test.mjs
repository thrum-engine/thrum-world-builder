// The Casting board: one thing changes at a time, and nothing is paid for twice.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { boardOf, changes, fromWords, orderOf, shortDiff } from '../web/studio/board.js';
import { byNeed, levelOf, placed, verdict } from '../web/studio/beside.js';

const gen = (id, prompt, seed, more = {}) => ({ gen: { id, prompt, seed, created_at: `2027-01-01T00:00:0${id.slice(-1)}`, quality_tier: 'master', coverage_mode: 'unobstructed_anatomy', parent_id: null, ...more }, ids: [id] });

test('only the changed words are said, with a little around them', () => {
  const a = 'A tall woman with long tight curls, green eyes and a calm look in the morning light.';
  const b = 'A tall woman with long loose curls, green eyes and a calm look in the morning light.';
  assert.deepEqual(changes(a, b).filter(([k]) => k !== 'same'), [['gone', 'tight'], ['new', 'loose']]);
  assert.equal(shortDiff(a, b), '<span>A tall woman with long</span> <del>tight</del> <ins>loose</ins> <span>curls, green eyes …</span>');
  assert.equal(shortDiff(a, `${a}\n`), '');
  assert.equal(shortDiff('red <b>', 'red <i>').includes('<b>'), false);
});

test('a wording is a row, a seed rolled twice is a column', () => {
  const { rows, shared } = boardOf([gen('g1', 'one', 7), gen('g2', 'one', 8), gen('g3', 'two', 7)], [{ words: 'three', seed: 7, job: 'j' }]);
  assert.deepEqual(rows.map((r) => r.words), ['three', 'two', 'one']);
  assert.deepEqual(shared, [7]);
  assert.equal(rows[0].pending.length, 1);
});

test('changing words keeps the seed, and sends no reference', () => {
  const { body } = orderOf({ change: 'words', words: ' two ', seed: 7, tier: 'master', count: 8 }, []);
  assert.deepEqual([body.seed, body.seed_locked, body.seed_mode, body.count, body.custom_positive, body.parent_id], [7, true, 'same', 1, 'two', undefined]);
  const many = orderOf({ change: 'seeds', words: 'two', seed: 1, tier: 'draft', count: 8 }, []).body;
  assert.deepEqual([many.seed_locked, many.count, many.quality_tier], [false, 8, 'draft']);
});

test('what was drawn already is found, unless it was grown out of a draft', () => {
  const ask = (rolls) => orderOf({ change: 'words', words: 'one', seed: 7, tier: 'master', count: 1 }, rolls).known?.gen.id;
  assert.equal(ask([gen('g1', 'one ', 7)]), 'g1');
  assert.equal(ask([gen('g1', 'one', 7, { quality_tier: 'draft' })]), undefined);
  assert.equal(ask([gen('g1', 'one', 7, { parent_id: 'g0' })]), undefined);
  assert.equal(fromWords({ parent_id: 'g0', coverage_mode: 'unobstructed_anatomy' }), false);
});

const order = {
  width: 100, height: 100,
  fields: [{ id: 'a', label: 'head with hair, front' }, { id: 'b', label: 'head with hair, back' }, { id: 'c', label: 'head with hair, her left' }],
  identity: { views: [{ field: 'a', level: 'ok', lines: [] }, { field: 'b', level: 'lost', lines: [{ level: 'lost', title: 'Curl' }] }, { field: 'c', level: 'ok', lines: [] }] },
  check: { checks: [{ id: 'sharp', field: 'c', ok: false }] },
};

test('the worst view comes first, and somebody else is worse than a soft picture', () => {
  assert.deepEqual(byNeed(order).map((f) => f.id), ['b', 'c', 'a']);
  assert.deepEqual(verdict(order), { level: 'lost', text: 'Lost: curl', where: 'back' });
  assert.equal(levelOf({ ...order, check: { checks: [{ id: 'person', field: 'a', ok: false }] } }, 'a'), 'lost');
});

test('a piece of a picture fills its window', () => {
  assert.equal(placed([25, 50, 50, 25], [100, 100]), 'left:-50.000%;top:-200.000%;width:200.000%;height:400.000%');
});

import { meter, threeOf } from '../web/studio/machines.js';
const card = (id, price, seconds, more = {}) => ({ id, name: id, price, stock: 'some', sheets: { seconds, usd: (price * seconds) / 3600 }, ...more });

test('three cards out of many: the cheapest, the fastest, and one between that is worth it', () => {
  const all = [card('small', 0.5, 9000), card('middle', 1.5, 3500), card('large', 2.7, 2400), card('silly', 9, 1500), card('gone', 0.1, 100, { stock: 'none' }), card('poor', 2, 8000)];
  assert.deepEqual(threeOf(all).map(({ name, g }) => [name, g.id]), [['Cheap', 'small'], ['Balanced', 'middle'], ['Fast', 'large']]);
  assert.deepEqual(threeOf([card('one', 1, 100), card('worse', 1, 200)]).map(({ name, g }) => [name, g.id]), [['Best now', 'one']]);
  assert.deepEqual(threeOf([card('small', 1, 2100), card('dearer and slower', 2.7, 1140), card('large', 3.2, 780)]).map(({ name, g }) => [name, g.id]), [['Cheap', 'small'], ['Fast', 'large']]);
  assert.deepEqual(threeOf([]), []);
});

test('the meter says what is spent, how much of it was drawing and how long the money lasts', () => {
  const now = Date.parse('2027-01-01T02:00:00Z');
  const ov = { balance_usd: 9, pods: [
    { status: 'RUNNING', total_per_hr: 2.5, drawn_here: true, started_at: '2027-01-01T00:00:00Z', drew_s: 1800, est_session_usd: 5 },
    { status: 'RUNNING', total_per_hr: 0.5 }, { status: 'EXITED', total_per_hr: 9 }] };
  const m = meter(ov, now);
  assert.deepEqual([m.rate, m.spent, m.share, m.hours, m.others.length], [3, 5, 0.25, 3, 1]);
  assert.equal(meter({ pods: [], balance_usd: 9 }).rate, 0);
});
