import Phaser from 'phaser';
import { DPR } from './render/dpr';
import { BootScene } from './scenes/BootScene';
import { GameOverScene } from './scenes/GameOverScene';
import { GameScene } from './scenes/GameScene';
import { HowToScene } from './scenes/HowToScene';
import { MenuScene } from './scenes/MenuScene';
import { WORLD } from './sim/constants';

// Render text at device resolution by default so it stays crisp under the
// DPR-zoomed cameras (see render/dpr.ts).
const textFactory = Phaser.GameObjects.GameObjectFactory.prototype.text;
(Phaser.GameObjects.GameObjectFactory.prototype as unknown as Record<string, unknown>).text =
  function (
    this: Phaser.GameObjects.GameObjectFactory,
    x: number,
    y: number,
    content?: string | string[],
    style?: Phaser.Types.GameObjects.Text.TextStyle,
  ) {
    return textFactory.call(this, x, y, content ?? '', { resolution: DPR, ...style });
  };

const isParallelBotPage =
  import.meta.env.DEV &&
  new URLSearchParams(window.location.search).get('botRenderer') === 'canvas';

const config: Phaser.Types.Core.GameConfig = {
  type: isParallelBotPage ? Phaser.CANVAS : Phaser.AUTO,
  parent: 'app',
  width: WORLD.w * DPR,
  height: WORLD.h * DPR,
  backgroundColor: '#f4efe3',
  scale: {
    mode: Phaser.Scale.FIT,
    autoCenter: Phaser.Scale.CENTER_BOTH,
  },
  render: { antialias: true },
  scene: [BootScene, MenuScene, HowToScene, GameScene, GameOverScene],
};

// Phones are gated for now: the fixed 1600x1000 playfield shrinks below
// playability on small displays. Tablets and up are fine.
const MIN_SCREEN_DIM = 500;
const smallestScreenDim = Math.min(
  window.screen?.width || Infinity,
  window.screen?.height || Infinity,
);

if (smallestScreenDim < MIN_SCREEN_DIM) {
  document.getElementById('small-screen')?.removeAttribute('hidden');
  document.querySelector('#launch-screen')?.classList.add('is-hidden');
} else {
  const fonts = ['400 16px Rubik', '500 16px Rubik', '700 16px Rubik'];
  Promise.all(fonts.map((f) => document.fonts.load(f)))
    .catch(() => undefined)
    .then(() => {
      new Phaser.Game(config);
      window.requestAnimationFrame(() => {
        document.querySelector('#launch-screen')?.classList.add('is-hidden');
      });
    });
}
