// Line drawings used in the lessons. Colours come from the style sheet.
const box = (x, y, w, h, title, sub = '', fill = 'var(--panel)') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" style="fill:${fill}"/><text x="${x + w / 2}" y="${y + h / 2 + (sub ? -4 : 5)}" text-anchor="middle" style="font-weight:650;fill:var(--ink)">${title}</text>${sub ? `<text x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" class="s">${sub}</text>` : ''}`;
const arrow = d => `<path d="${d}" style="fill:none;stroke:var(--soft);stroke-width:1.8" marker-end="url(#tip)"/>`;
const frame = (w, h, label, body) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}" style="display:block;width:100%;max-width:${w}px;margin:auto;font:14px 'Red Hat Text',system-ui,sans-serif"><style>.s{font-size:13px;fill:var(--soft)}</style><defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 8 4 0 8z" style="fill:var(--soft)"/></marker></defs>${body}</svg>`;

const net = (() => {
  const cols = [[34, [84]], [92, [48, 72, 96, 120]], [150, [48, 72, 96, 120]], [208, [84]]];
  let out = '';
  for (let c = 0; c < 3; c++) for (const a of cols[c][1]) for (const b of cols[c + 1][1]) out += `<path d="M${cols[c][0]} ${a}L${cols[c + 1][0]} ${b}" style="stroke:var(--line);stroke-width:1.2"/>`;
  cols.forEach(([x, ys], c) => ys.forEach(y => { out += `<circle cx="${x}" cy="${y}" r="9" style="fill:${c === 0 ? 'var(--classic)' : c === 3 ? 'var(--pinn)' : 'var(--soft)'}"/>`; }));
  return out + '<text x="34" y="118" text-anchor="middle" class="s">x</text><text x="208" y="118" text-anchor="middle" class="s">T̂(x)</text><text x="121" y="28" text-anchor="middle" style="font-weight:650;fill:var(--ink)">Network with knobs θ</text>';
})();

export const FIGURES = {
  pinn: frame(350, 372, 'How a PINN works: network, derivatives, residual, loss, optimiser', `${net}
${arrow('M222 84H262')}${box(266, 58, 80, 52, 'T̂′, T̂″', 'chain rule')}
${arrow('M306 114V166')}${box(196, 170, 150, 54, 'Equation', 'r = T̂″ − m² T̂')}
${arrow('M208 124V148H90V166')}${box(8, 170, 166, 54, 'Boundary', 'T̂(0) − 1,  T̂′(1)')}
${arrow('M91 228V262H130V278')}${arrow('M271 228V262H220V278')}
${box(76, 282, 198, 52, 'Loss L(θ)', 'mean of all squares', 'var(--mark)')}
${arrow('M72 308H4V28H40')}<text x="175" y="360" text-anchor="middle" class="s">The optimiser changes θ until L is small.</text>`),
  mesh: (() => {
    let tri = '', cells = '', dots = '';
    const P = (i, j) => [10 + i * 30, 30 + j * 30];
    for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) { const [x, y] = P(i, j); tri += `<path d="M${x} ${y}h30v30h-30zM${x} ${y}l30 30" style="fill:none;stroke:var(--classic);stroke-width:1.3"/>`; }
    for (let i = 0; i <= 5; i++) for (let j = 0; j <= 4; j++) { const [x, y] = P(i, j); cells += `<circle cx="${x}" cy="${y}" r="3.2" style="fill:var(--classic)"/>`; }
    let s = 7; const rnd = () => (s = s * 16807 % 2147483647) / 2147483647;
    for (let i = 0; i < 62; i++) dots += `<circle cx="${190 + 150 * rnd()}" cy="${30 + 120 * rnd()}" r="2.8" style="fill:var(--pinn)"/>`;
    return frame(350, 196, 'A finite element mesh beside the scattered collocation points of a PINN', `${tri}${cells}<rect x="190" y="30" width="150" height="120" style="fill:none;stroke:var(--line);stroke-width:1.3"/>${dots}
<text x="85" y="18" text-anchor="middle" style="font-weight:650;fill:var(--ink)">FEM: mesh</text><text x="265" y="18" text-anchor="middle" style="font-weight:650;fill:var(--ink)">PINN: points</text>
<text x="85" y="172" text-anchor="middle" class="s">Unknowns sit on the nodes.</text><text x="265" y="172" text-anchor="middle" class="s">Unknowns are the weights.</text><text x="265" y="189" text-anchor="middle" class="s">Points only test the equation.</text>`);
  })(),
};
