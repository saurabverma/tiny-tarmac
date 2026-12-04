import Phaser from 'phaser';
import { COLORS, FONT, toCss } from '../render/theme';
import { WORLD } from '../sim/constants';
import type { Simulation } from '../sim/Simulation';
import type { AirportDef, Tone } from '../sim/types';
import type { TimeOfDaySnapshot } from './timeOfDay';

const TONE_COLOR: Record<Tone, number> = {
  info: COLORS.ink,
  warn: COLORS.warn,
  danger: COLORS.danger,
  good: COLORS.good,
};

export class Hud {
  private scene: Phaser.Scene;
  private score: Phaser.GameObjects.Text;
  private clock: Phaser.GameObjects.Text;
  private clockDetail: Phaser.GameObjects.Text;
  private speedPill: Phaser.GameObjects.Text;
  private accentCss: string;
  private windG: Phaser.GameObjects.Graphics;
  private pauseG: Phaser.GameObjects.Graphics;
  private pauseText: Phaser.GameObjects.Text;
  private toasts: Phaser.GameObjects.Text[] = [];

  constructor(scene: Phaser.Scene, def: AirportDef, onCycleSpeed?: () => void) {
    this.scene = scene;
    const ink = toCss(COLORS.ink);
    const soft = toCss(COLORS.inkSoft);

    scene.add
      .text(30, 22, `${def.name.toUpperCase()} · ${def.code}`, {
        fontFamily: FONT,
        fontSize: '26px',
        fontStyle: '700',
        color: ink,
      })
      .setLetterSpacing(3)
      .setDepth(10);
    scene.add
      .text(30, 56, 'landing', { fontFamily: FONT, fontSize: '13px', color: soft })
      .setDepth(10);
    this.windG = scene.add.graphics().setDepth(10);

    this.score = scene.add
      .text(30, 82, '0', {
        fontFamily: FONT,
        fontSize: '44px',
        fontStyle: '700',
        color: ink,
      })
      .setOrigin(0, 0)
      .setDepth(10);
    scene.add
      .text(30, 132, 'SCORE', { fontFamily: FONT, fontSize: '12px', color: soft })
      .setOrigin(0, 0)
      .setLetterSpacing(3)
      .setDepth(10);
    this.accentCss = toCss(def.accent);
    this.speedPill = scene.add
      .text(WORLD.w - 30, 92, '1×', {
        fontFamily: FONT,
        fontSize: '15px',
        fontStyle: '700',
        color: ink,
        backgroundColor: 'rgba(255,253,247,0.85)',
      })
      .setPadding(9, 4, 9, 4)
      .setOrigin(1, 0)
      .setDepth(10)
      .setInteractive({ useHandCursor: true });
    if (onCycleSpeed) this.speedPill.on('pointerdown', onCycleSpeed);
    scene.add
      .text(WORLD.w - 30, 124, 'SPEED · F', { fontFamily: FONT, fontSize: '10px', color: soft })
      .setOrigin(1, 0)
      .setLetterSpacing(3)
      .setDepth(10);

    this.clock = scene.add
      .text(WORLD.w / 2, 15, '00:00', {
        fontFamily: FONT,
        fontSize: '21px',
        fontStyle: '700',
        color: ink,
      })
      .setOrigin(0.5, 0)
      .setDepth(10);
    this.clockDetail = scene.add
      .text(WORLD.w / 2, 43, 'DAY · SHIFT 00:00', {
        fontFamily: FONT,
        fontSize: '11px',
        color: soft,
      })
      .setOrigin(0.5, 0)
      .setLetterSpacing(2)
      .setDepth(10);

    scene.add
      .text(
        30,
        WORLD.h - 34,
        'S select · arrows steer · R runway · 1-4 pick · H hold · F speed · space pause · M mute',
        {
          fontFamily: FONT,
          fontSize: '13px',
          color: soft,
          backgroundColor: 'rgba(255,253,247,0.7)',
        },
      )
      .setPadding(6, 3, 6, 3)
      .setDepth(10)
      .setAlpha(0.9);

    this.pauseG = scene.add.graphics().setDepth(20).setVisible(false);
    this.pauseG.fillStyle(COLORS.bg, 0.55);
    this.pauseG.fillRect(0, 0, WORLD.w, WORLD.h);
    this.pauseText = scene.add
      .text(WORLD.w / 2, WORLD.h / 2, 'PAUSED', {
        fontFamily: FONT,
        fontSize: '54px',
        fontStyle: '700',
        color: ink,
      })
      .setOrigin(0.5)
      .setLetterSpacing(10)
      .setDepth(21)
      .setVisible(false);
  }

  update(sim: Simulation, paused: boolean, timeOfDay: TimeOfDaySnapshot, speed = 1): void {
    this.speedPill.setText(`${speed}×`);
    this.speedPill.setColor(speed > 1 ? this.accentCss : toCss(COLORS.ink));
    this.score.setText(String(sim.scoring.score));
    const m = Math.floor(sim.t / 60);
    const s = Math.floor(sim.t % 60);
    this.clock.setText(timeOfDay.clock);
    this.clockDetail.setText(
      `${timeOfDay.phaseLabel} · SHIFT ${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`,
    );

    this.windG.clear();
    const a = sim.runways[0].angle();
    const cx = 108;
    const cy = 63;
    const len = 15;
    this.windG.lineStyle(2.5, COLORS.ink, 0.75);
    this.windG.lineBetween(
      cx - Math.cos(a) * len,
      cy - Math.sin(a) * len,
      cx + Math.cos(a) * len,
      cy + Math.sin(a) * len,
    );
    const tipX = cx + Math.cos(a) * len;
    const tipY = cy + Math.sin(a) * len;
    this.windG.fillStyle(COLORS.ink, 0.75);
    this.windG.fillTriangle(
      tipX + Math.cos(a) * 7,
      tipY + Math.sin(a) * 7,
      tipX + Math.cos(a + 2.5) * 6,
      tipY + Math.sin(a + 2.5) * 6,
      tipX + Math.cos(a - 2.5) * 6,
      tipY + Math.sin(a - 2.5) * 6,
    );

    this.pauseG.setVisible(paused);
    this.pauseText.setVisible(paused);
  }

  toast(text: string, tone: Tone = 'info'): void {
    for (const t of this.toasts) t.y -= 34;
    const obj = this.scene.add
      .text(WORLD.w / 2, WORLD.h - 74, text, {
        fontFamily: FONT,
        fontSize: '17px',
        fontStyle: '500',
        color: toCss(TONE_COLOR[tone]),
      })
      .setOrigin(0.5)
      .setDepth(11)
      .setAlpha(0);
    this.toasts.push(obj);
    if (this.toasts.length > 4) {
      const old = this.toasts.shift();
      old?.destroy();
    }
    this.scene.tweens.add({ targets: obj, alpha: 1, y: obj.y - 8, duration: 180 });
    this.scene.time.delayedCall(3100, () => {
      this.scene.tweens.add({
        targets: obj,
        alpha: 0,
        y: obj.y - 14,
        duration: 350,
        onComplete: () => {
          obj.destroy();
          this.toasts = this.toasts.filter((t) => t !== obj);
        },
      });
    });
  }
}
