import Phaser from 'phaser';
import { AIRPORTS } from '../config/airports';
import { MEDAL_COLORS, type Medal } from '../meta';
import { setupCamera } from '../render/dpr';
import { drawMetalMedal } from '../render/medals';
import { COLORS, FONT, toCss } from '../render/theme';
import { submitScore, standing, type WorldScores } from '../net/worldScores';
import { WORLD } from '../sim/constants';
import type { GameOverReason } from '../sim/types';
import { sound } from '../ui/Sound';
import { gameOverHeadline } from '../ui/gameOverCopy';

interface GameOverData {
  airportId: string;
  score: number;
  reason: GameOverReason;
  text: string;
  newBest: boolean;
  medal: Medal;
  daily: string | null;
  samples: number[];
  time: number;
  stats: { landings: number; departures: number; cancellations: number; goArounds: number };
}

const WORLD_GRAPH = { x: WORLD.w / 2 - 260, y: 556, w: 520, h: 96 };

export class GameOverScene extends Phaser.Scene {
  private data_!: GameOverData;
  private worldG!: Phaser.GameObjects.Graphics;
  private worldStatus!: Phaser.GameObjects.Text;
  private alive = false;

  constructor() {
    super('gameover');
  }

  init(data: GameOverData) {
    this.data_ = data;
  }

  create() {
    setupCamera(this);
    this.alive = true;
    this.events.once('shutdown', () => {
      this.alive = false;
    });
    const d = this.data_;
    const accent = AIRPORTS.find((a) => a.id === d.airportId)?.accent ?? COLORS.warn;
    const ink = toCss(COLORS.ink);
    const soft = toCss(COLORS.inkSoft);
    const cx = WORLD.w / 2;

    const g = this.add.graphics();
    g.fillStyle(COLORS.bg, 1);
    g.fillRect(0, 0, WORLD.w, WORLD.h);
    g.fillStyle(COLORS.ink, 0.1);
    g.fillRoundedRect(cx - 370 + 10, 186 + 12, 740, 648, 26);
    g.fillStyle(COLORS.paper, 1);
    g.fillRoundedRect(cx - 370, 186, 740, 648, 26);

    if (d.daily) {
      this.add
        .text(cx, 214, `DAILY SHIFT · ${d.daily}`, {
          fontFamily: FONT,
          fontSize: '13px',
          fontStyle: '700',
          color: toCss(accent),
        })
        .setOrigin(0.5)
        .setLetterSpacing(3);
    }

    this.add
      .text(cx, 252, gameOverHeadline(d.reason), {
        fontFamily: FONT,
        fontSize: '36px',
        fontStyle: '700',
        color: toCss(COLORS.danger),
      })
      .setOrigin(0.5)
      .setLetterSpacing(5);
    this.add
      .text(cx, 293, d.text, { fontFamily: FONT, fontSize: '17px', color: ink })
      .setOrigin(0.5);

    this.add
      .text(cx, 356, String(d.score), {
        fontFamily: FONT,
        fontSize: '64px',
        fontStyle: '700',
        color: ink,
      })
      .setOrigin(0.5);
    this.add
      .text(cx, 400, 'FINAL SCORE', { fontFamily: FONT, fontSize: '12px', color: soft })
      .setOrigin(0.5)
      .setLetterSpacing(4);

    const badges: { text: string; color: number; medal?: Exclude<Medal, null> }[] = [];
    if (d.medal) {
      badges.push({
        text: `${d.medal.toUpperCase()} MEDAL`,
        color: MEDAL_COLORS[d.medal],
        medal: d.medal,
      });
    }
    if (d.newBest) badges.push({ text: 'NEW BEST', color: accent });
    badges.forEach((b, i) => {
      const bx = cx + (i - (badges.length - 1) / 2) * 190;
      if (b.medal) {
        drawMetalMedal(g, bx - 80, 428, 9, b.medal);
      } else {
        g.fillStyle(b.color, 1);
        g.fillCircle(bx - 70, 428, 7);
      }
      const badge = this.add
        .text(bx + 8, 428, b.text, {
          fontFamily: FONT,
          fontSize: '16px',
          fontStyle: '700',
          color: toCss(b.color),
        })
        .setOrigin(0.5)
        .setLetterSpacing(2);
      if (b.text === 'NEW BEST') {
        this.tweens.add({ targets: badge, alpha: 0.35, duration: 460, yoyo: true, repeat: -1 });
      }
    });

    const m = Math.floor(d.time / 60);
    const s = Math.floor(d.time % 60);
    this.add
      .text(
        cx,
        458,
        `${d.stats.landings} landings · ${d.stats.departures} departures · ` +
          `${d.stats.cancellations} cancelled · ${d.stats.goArounds} go-arounds · ` +
          `${m}:${String(s).padStart(2, '0')} on shift`,
        { fontFamily: FONT, fontSize: '14px', color: soft },
      )
      .setOrigin(0.5);

    // traffic-over-time sparkline
    if (d.samples.length >= 3) {
      const gx = cx - 260;
      const gy = 482;
      const gw = 520;
      const gh = 44;
      const maxV = Math.max(4, ...d.samples);
      g.lineStyle(1.5, COLORS.ink, 0.15);
      g.lineBetween(gx, gy + gh, gx + gw, gy + gh);
      g.lineStyle(2, accent, 0.85);
      g.beginPath();
      d.samples.forEach((v, i) => {
        const px = gx + (gw * i) / (d.samples.length - 1);
        const py = gy + gh - (gh - 6) * (v / maxV);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      });
      g.strokePath();
      this.add
        .text(cx, 534, 'planes in the air over your shift', {
          fontFamily: FONT,
          fontSize: '10px',
          color: soft,
        })
        .setOrigin(0.5)
        .setLetterSpacing(1.5);
    }

    // worldwide score distribution (fills in when the API responds)
    this.worldG = this.add.graphics();
    this.worldStatus = this.add
      .text(cx, WORLD_GRAPH.y + WORLD_GRAPH.h / 2, 'comparing with controllers worldwide…', {
        fontFamily: FONT,
        fontSize: '13px',
        color: soft,
      })
      .setOrigin(0.5);
    void submitScore(d.airportId, d.score).then((world) => {
      if (!this.alive) return;
      if (!world || world.total < 1) {
        this.worldStatus.setText('world scores unavailable right now');
        return;
      }
      this.drawWorldGraph(world, d.score, accent);
    });

    const btnY = 748;
    g.fillStyle(accent, 1);
    g.fillRoundedRect(cx - 190, btnY, 175, 52, 14);
    this.add
      .text(cx - 102, btnY + 26, 'RETRY', {
        fontFamily: FONT,
        fontSize: '19px',
        fontStyle: '700',
        color: toCss(COLORS.paper),
      })
      .setOrigin(0.5)
      .setLetterSpacing(2);

    g.lineStyle(2, COLORS.ink, 0.55);
    g.strokeRoundedRect(cx + 15, btnY, 175, 52, 14);
    this.add
      .text(cx + 102, btnY + 26, 'AIRPORTS', {
        fontFamily: FONT,
        fontSize: '19px',
        fontStyle: '700',
        color: ink,
      })
      .setOrigin(0.5)
      .setLetterSpacing(2);

    this.input.on('pointerdown', (p: Phaser.Input.Pointer) => {
      if (p.worldY >= btnY && p.worldY <= btnY + 52) {
        if (p.worldX >= cx - 190 && p.worldX <= cx - 15) {
          sound.confirm();
          this.scene.start('game', { airportId: this.data_.airportId });
          return;
        }
        if (p.worldX >= cx + 15 && p.worldX <= cx + 190) {
          sound.select();
          this.scene.start('menu');
          return;
        }
      }
    });
  }

  /** Mini-Motorways-style normalized distribution with your run marked on it. */
  private drawWorldGraph(world: WorldScores, score: number, accent: number) {
    const { x: gx, y: gy, w: gw, h: gh } = WORLD_GRAPH;
    const g = this.worldG;
    const soft = toCss(COLORS.inkSoft);
    this.worldStatus.setVisible(false);

    const maxScore = Math.max(
      10,
      score,
      ...Object.keys(world.dist).map((k) => Number(k)),
    );
    // bucket the histogram so the curve stays readable at any score range
    const buckets = Math.min(48, maxScore + 1);
    const per = (maxScore + 1) / buckets;
    const counts = new Array<number>(buckets).fill(0);
    for (const [k, count] of Object.entries(world.dist)) {
      const b = Math.min(buckets - 1, Math.floor(Number(k) / per));
      counts[b] += count;
    }
    // light smoothing so sparse data reads as a curve, not a comb
    const smooth = counts.map((c, i) => {
      const prev = counts[i - 1] ?? 0;
      const next = counts[i + 1] ?? 0;
      return (prev + c * 2 + next) / 4;
    });
    const maxCount = Math.max(...smooth, 1);

    // filled area
    const baseline = gy + gh;
    const pts: { x: number; y: number }[] = [{ x: gx, y: baseline }];
    smooth.forEach((c, i) => {
      pts.push({
        x: gx + (gw * (i + 0.5)) / buckets,
        y: baseline - (gh - 14) * (c / maxCount),
      });
    });
    pts.push({ x: gx + gw, y: baseline });
    g.fillStyle(accent, 0.18);
    g.fillPoints(pts, true);
    g.lineStyle(2.5, accent, 0.9);
    g.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) g.moveTo(p.x, p.y);
      else g.lineTo(p.x, p.y);
    });
    g.strokePath();
    g.lineStyle(1.5, COLORS.ink, 0.15);
    g.lineBetween(gx, baseline, gx + gw, baseline);

    // your run, marked on the curve
    const px = gx + gw * Math.min(1, (score + 0.5) / (maxScore + 1));
    g.lineStyle(2.5, COLORS.ink, 0.85);
    for (let y = gy + 6; y < baseline; y += 9) {
      g.lineBetween(px, y, px, Math.min(baseline, y + 5));
    }
    g.fillStyle(COLORS.ink, 1);
    g.fillCircle(px, baseline, 4.5);
    this.add
      .text(Math.min(gx + gw - 30, Math.max(gx + 30, px)), gy - 4, `YOU · ${score}`, {
        fontFamily: FONT,
        fontSize: '12px',
        fontStyle: '700',
        color: toCss(COLORS.ink),
        backgroundColor: 'rgba(255,253,247,0.9)',
      })
      .setPadding(6, 2, 6, 2)
      .setOrigin(0.5, 1);

    const { topPct } = standing(world, score);
    const label =
      world.total >= 10
        ? `TOP ${topPct}%  ·  ${world.total.toLocaleString()} shifts flown worldwide`
        : `${world.total.toLocaleString()} shift${world.total === 1 ? '' : 's'} flown worldwide`;
    this.add
      .text(WORLD.w / 2, gy + gh + 18, label, {
        fontFamily: FONT,
        fontSize: '13px',
        fontStyle: '700',
        color: soft,
      })
      .setOrigin(0.5)
      .setLetterSpacing(1.5);
  }
}
