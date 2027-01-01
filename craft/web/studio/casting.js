// Casting as one picture with five photographs (casting_sheet.py): the sizes to roll at, the parts to zoom in on, and the copies that are large enough.

import { cents, short, span } from './machines.js';

export const SHEET = 'casting_sheet';
export const isSheet = (g) => (g?.framing || g) === SHEET;
export const WHOLE = ['front', 'side', 'back'];

export const SIZES = {
  draft: { label: 'Draft', size: '3456 × 1728', why: 'Quick, to find the words. You can grow a draft you like into a Master (keeping the same person), or roll fresh at Master.' },
  master: { label: 'Master', size: '11008 × 5504', why: 'Default full-resolution sheet. Choose and lock the person here for the character sheets.' },
};
export const tierOf = (quality) => (quality === 'master' ? 'master' : 'draft');

// What a number of rolls takes on the machine in use. The seconds come from the server, which measures them (machines.py).
export function estimateText(cost, tier, count, grey) {
  const one = cost?.[tier]?.seconds;
  if (!one) return '';
  const s = count * (one + (grey ? cost.grey?.seconds || 0 : 0));
  const price = cost.usd_per_hour ? `, ${cents((s / 3600) * cost.usd_per_hour)}` : '';
  return `${count}× takes about ${span(s)}${price} on ${cost.gpu ? `the ${short(cost.gpu)}` : 'an A40'}`;
}

// From when on a picture that is being drawn takes suspiciously long.
export const slowAfter = (quality, cost) => Math.max(95, 2.5 * (cost?.[tierOf(quality)]?.seconds || (tierOf(quality) === 'master' ? 270 : 20)));

// Where each photograph stands, as shares of the picture. The check of the roll has found them; without it nobody knows.
export function fieldsOf(g) {
  const f = g?.sheet_check?.fields;
  if (!f || !g.width || !g.height) return null;
  return Object.fromEntries(Object.entries(f).map(([n, [x, y, w, h]]) => [n, { x: x / g.width, y: y / g.height, w: w / g.width, h: h / g.height }]));
}

// The same picture, as a copy that is at least this wide.
export const sized = (url, w) => `${url}${url.includes('?') ? '&' : '?'}w=${w}`;

// What the buttons above the picture zoom in on: name -> share of the picture.
export function cropsOf(g) {
  if (!isSheet(g)) return null;
  const at = fieldsOf(g) || { front: { x: 0.01, y: 0.02, w: 0.2, h: 0.96 }, side: { x: 0.28, y: 0.02, w: 0.1, h: 0.96 }, back: { x: 0.45, y: 0.02, w: 0.2, h: 0.96 }, head: { x: 0.7, y: 0.01, w: 0.28, h: 0.49 }, profile: { x: 0.7, y: 0.51, w: 0.28, h: 0.49 } };
  const part = (f, x, y, w, h) => ({ x: f.x + x * f.w, y: f.y + y * f.h, w: w * f.w, h: h * f.h });
  return [
    ['front', 'Front', at.front], ['side', 'Side', at.side], ['back', 'Back', at.back],
    ['face', 'Face', part(at.head, 0.15, 0.08, 0.7, 0.8)], ['eyes', 'Eyes', part(at.head, 0.26, 0.32, 0.48, 0.2)], ['profile', 'Profile', at.profile],
    ['hands', 'Hands', part(at.front, 0, 0.46, 1, 0.16)], ['feet', 'Feet', part(at.front, 0.2, 0.9, 0.6, 0.11)],
  ].map(([id, label, box]) => ({ id, label, box }));
}

// The same picture in several widths, so that a large one is there at once and sharp when it is looked at closely.
export function widthsOf(url, g) {
  if (!g?.width || g.width <= 2752) return null;
  return [...[1100, 2752, 5504].filter((w) => w < g.width).map((w) => ({ w, src: sized(url, w) })), { w: g.width, src: url }];
}
