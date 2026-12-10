// Draws a level's board states (from build.py's states.txt data) onto canvases.
//   data.board "WxH", data.objs[k] "KIND:x,y[>x,y];...", node.o -> objs index, node.b "x,y;..." (snake, head first)
// Snake: numbered squares, 1 = tail ... N = head (white outline). Apple 🍎, wall 🪨, portals as
// paired purple / yellow swirl tiles, bonfire 💡 lit only while the snake occupies all four
// cardinal neighbours (needed to win), else a grey bulb. Palette follows the game: purple board,
// yellow snake. The data's y axis points up, so rows are flipped (screen row = H - 1 - y).

const PORTAL_COLORS = ['#c77dff', '#ffd23f', '#4fd6c8', '#ff7eb6'];
const CHECKER = ['#8467ad', '#5b3d87'], INK = '#3b2260';
const SNAKE_TAIL = [250, 222, 140], SNAKE_HEAD = [240, 150, 30];

const glyphs = new Map();
function glyph(ch, px, grey = false) {
  const key = `${ch}|${px}|${grey}`;
  if (glyphs.has(key)) return glyphs.get(key);
  const c = Object.assign(document.createElement('canvas'), { width: px, height: px }), g = c.getContext('2d');
  g.font = `${Math.round(px * 0.78)}px "Segoe UI Emoji","Apple Color Emoji","Noto Color Emoji",sans-serif`;
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(ch, px / 2, px * 0.54);
  if (grey) {                       // desaturate + darken by hand (ctx.filter is not everywhere)
    const im = g.getImageData(0, 0, px, px), d = im.data;
    for (let k = 0; k < d.length; k += 4) {
      d[k] = d[k + 1] = d[k + 2] = (0.3 * d[k] + 0.59 * d[k + 1] + 0.11 * d[k + 2]) * 0.55;
      d[k + 3] *= 0.8;
    }
    g.putImageData(im, 0, 0);
  }
  glyphs.set(key, c);
  return c;
}

function swirl(g, cx, cy, r) {
  g.strokeStyle = INK; g.lineWidth = Math.max(1.5, r * 0.16); g.lineCap = 'round';
  g.beginPath();
  for (let a = 0; a <= 4.2 * Math.PI; a += 0.2) {
    const rr = r * a / (4.2 * Math.PI);
    g.lineTo(cx + rr * Math.cos(a), cy + rr * Math.sin(a));
  }
  g.stroke();
}

export function boardRenderer(data, frameColor) {
  const [W, H] = (data.board || '1x1').split('x').map(Number);
  const cell = (x, y) => [x, H - 1 - y];
  const pairs = new Map();
  const objs = (data.objs || []).map(str => {
    const o = { WALL: [], APPLE: [], BONFIRE: [], PORTAL: [] };
    for (const tok of str.split(';').filter(Boolean)) {
      const [kind, rest] = tok.split(':'), [a, b] = rest.split('>');
      const xy = cell(...a.split(',').map(Number));
      if (kind !== 'PORTAL') o[kind].push(xy);
      else {
        const key = [a, b].sort().join('|');
        if (!pairs.has(key)) pairs.set(key, pairs.size);
        o.PORTAL.push([...xy, PORTAL_COLORS[pairs.get(key) % PORTAL_COLORS.length]]);
      }
    }
    return o;
  });
  const has = kind => objs.some(o => o[kind].length);

  // Canvas of node n's board: `px` per square, a `border` px frame in frameColor(n), optional badge text.
  function draw(n, px, border = 0, badge = '') {
    const cv = Object.assign(document.createElement('canvas'), { width: W * px + 2 * border, height: H * px + 2 * border });
    const g = cv.getContext('2d');
    g.fillStyle = frameColor(n); g.fillRect(0, 0, cv.width, cv.height);
    g.translate(border, border);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      g.fillStyle = CHECKER[(x + y) & 1]; g.fillRect(x * px, y * px, px, px);
    }
    if (n.b == null) return cv;
    const o = objs[n.o], pad = Math.max(1, Math.round(px * 0.06));
    const snake = n.b.split(';').filter(Boolean).map(c => cell(...c.split(',').map(Number)));
    const at = new Set(snake.map(String)), portals = new Set(o.PORTAL.map(([x, y]) => `${x},${y}`));
    for (const [x, y, color] of o.PORTAL) {
      g.fillStyle = color; g.fillRect(x * px, y * px, px, px);
      swirl(g, (x + .5) * px, (y + .5) * px, px * 0.32);
    }
    for (const [x, y] of o.WALL) g.drawImage(glyph('🪨', px), x * px, y * px);
    for (const [x, y] of o.APPLE) g.drawImage(glyph('🍎', px), x * px, y * px);
    for (const [x, y] of o.BONFIRE) {
      const lit = [[1, 0], [-1, 0], [0, 1], [0, -1]].every(([dx, dy]) => at.has(`${x + dx},${y + dy}`));
      if (lit) {
        const r = g.createRadialGradient((x + .5) * px, (y + .5) * px, 0, (x + .5) * px, (y + .5) * px, px * 0.7);
        r.addColorStop(0, 'rgba(255,214,90,.95)'); r.addColorStop(1, 'rgba(255,170,40,0)');
        g.fillStyle = r; g.fillRect(x * px, y * px, px, px);
      }
      g.drawImage(glyph('💡', px, !lit), x * px, y * px);
    }
    g.textAlign = 'center'; g.textBaseline = 'middle';
    snake.forEach(([x, y], k) => {                       // head first in the data; number from the tail
      const num = snake.length - k, t = snake.length > 1 ? (num - 1) / (snake.length - 1) : 1;
      const p = portals.has(`${x},${y}`) ? pad * 3 : pad;  // a portal under the snake shows as a frame
      g.fillStyle = `rgb(${SNAKE_TAIL.map((v, j) => Math.round(v + (SNAKE_HEAD[j] - v) * t))})`;
      g.fillRect(x * px + p, y * px + p, px - 2 * p, px - 2 * p);
      if (k === 0) {
        g.strokeStyle = '#fff'; g.lineWidth = pad * 1.2;
        g.strokeRect(x * px + p + pad * .6, y * px + p + pad * .6, px - 2 * p - pad * 1.2, px - 2 * p - pad * 1.2);
      }
      g.fillStyle = INK; g.font = `600 ${Math.round(px * (num >= 10 ? 0.4 : 0.5))}px system-ui, sans-serif`;
      g.fillText(num, (x + .5) * px, (y + .55) * px);
    });
    if (badge) {
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.font = `700 ${Math.round(px * 0.55)}px system-ui, sans-serif`;
      const w = g.measureText(badge).width + px * 0.4, h = px * 0.75;
      g.fillStyle = 'rgba(10,10,20,.85)'; g.fillRect(cv.width - w, 0, w, h);
      g.fillStyle = '#fff'; g.textAlign = 'center'; g.fillText(badge, cv.width - w / 2, h * 0.55);
    }
    return cv;
  }

  const key = () => '<div class="boardKey"><span>1…N snake tail→head (white = head)</span>' +
    (has('APPLE') ? '<span>🍎 apple</span>' : '') + (has('WALL') ? '<span>🪨 wall</span>' : '') +
    (has('BONFIRE') ? '<span>💡 bonfire (lit when all 4 sides are snake)</span>' : '') +
    (pairs.size ? `<span>${[...Array(pairs.size)].map((_, k) => `<i class="dot" style="background:${PORTAL_COLORS[k]}"></i>`).join('')}portal pairs</span>` : '') +
    '</div>';
  return { draw, key };
}
