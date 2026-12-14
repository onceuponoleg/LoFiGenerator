(() => {
  // Палитры и метаданные для 12 настроений
  const VALID_MOODS = [
    "rainy", "coffee", "night", "tokyo", "warm", "autumn",
    "forest", "dreamy", "summer", "cyber", "dawn", "vintage",
  ];

  function createRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  class LoFiVisualEngine {
    constructor() {
      const rng = createRng(202603);
      this.time = 0;
      this.lastTs = 0;
      this.smoothBass = 0;
      this.smoothMid = 0;
      this.smoothEnergy = 0;
      this.bins = new Uint8Array(64);

      this.currentMood = "rainy";
      this.prevMood = null;
      this.transition = 1.0;

      // Предвыделенные пулы частиц (ноль аллокаций на каждом кадре)
      this.rainDrops = Array.from({ length: 75 }, () => ({
        x: rng(), y: rng(), speed: 0.45 + rng() * 0.55, len: 10 + rng() * 16,
      }));
      this.glassDrops = Array.from({ length: 18 }, () => ({
        x: rng(), y: rng(), r: 1.4 + rng() * 2.4, vy: 0.015 + rng() * 0.035,
      }));
      this.stars = Array.from({ length: 55 }, () => ({
        x: rng(), y: rng() * 0.65, r: 0.7 + rng() * 1.4, phase: rng() * Math.PI * 2,
      }));
      this.buildings = Array.from({ length: 22 }, (_, i) => ({
        x: i / 22,
        w: 0.035 + rng() * 0.032,
        h: 0.20 + rng() * 0.44,
        winSeed: Math.floor(rng() * 1000),
        neon: rng() > 0.55 ? (rng() > 0.5 ? "#22d3ee" : "#f472b6") : null,
      }));
      this.leaves = Array.from({ length: 24 }, () => ({
        x: rng(), y: rng(), vy: 0.03 + rng() * 0.04, sway: rng() * Math.PI * 2,
        size: 3.5 + rng() * 4, color: rng() > 0.5 ? "#f59e0b" : "#ea580c",
      }));
      this.embers = Array.from({ length: 28 }, () => ({
        x: 0.68 + rng() * 0.24, y: 0.55 + rng() * 0.45,
        vy: 0.05 + rng() * 0.09, phase: rng() * Math.PI * 2, r: 1.2 + rng() * 2.2,
      }));
      this.fireflies = Array.from({ length: 26 }, () => ({
        x: rng(), y: 0.25 + rng() * 0.68, phase: rng() * Math.PI * 2, speed: 0.4 + rng() * 0.8,
      }));
      this.steam = Array.from({ length: 10 }, (_, i) => ({
        offset: i / 10, phase: rng() * Math.PI * 2,
      }));
      this.clouds = Array.from({ length: 7 }, () => ({
        x: rng(), y: 0.14 + rng() * 0.36, w: 0.14 + rng() * 0.16, speed: 0.008 + rng() * 0.012,
      }));
      this.bokeh = Array.from({ length: 16 }, () => ({
        x: rng(), y: 0.35 + rng() * 0.55, r: 6 + rng() * 16,
        hue: rng() > 0.5 ? "rgba(251, 191, 36, 0.14)" : "rgba(56, 189, 248, 0.12)",
        phase: rng() * Math.PI * 2,
      }));
      this.dust = Array.from({ length: 30 }, () => ({
        x: rng(), y: rng(), r: 0.6 + rng() * 1.2, phase: rng() * Math.PI * 2,
      }));

      this.trainX = -0.4;
      this.carX = 0.0;
      this.vinylAngle = 0;
      this.lightning = 0;
    }

    _updateAudio(analyser, isPlaying, dt) {
      let targetBass = 0.06 + 0.03 * Math.sin(this.time * 1.4);
      let targetMid = 0.05 + 0.02 * Math.cos(this.time * 1.1);
      let targetEnergy = 0.05;

      if (analyser && isPlaying) {
        if (this.bins.length !== analyser.frequencyBinCount) {
          this.bins = new Uint8Array(analyser.frequencyBinCount);
        }
        analyser.getByteFrequencyData(this.bins);
        const n = this.bins.length;
        let bSum = 0, mSum = 0, tSum = 0;
        const bEnd = Math.max(4, Math.floor(n * 0.16));
        const mEnd = Math.max(bEnd + 4, Math.floor(n * 0.55));
        for (let i = 0; i < n; i++) {
          const v = this.bins[i] / 255;
          tSum += v;
          if (i < bEnd) bSum += v;
          else if (i < mEnd) mSum += v;
        }
        targetBass = bSum / bEnd;
        targetMid = mSum / (mEnd - bEnd);
        targetEnergy = tSum / n;
      }

      const k = Math.min(1, dt * 8.5);
      this.smoothBass += (targetBass - this.smoothBass) * k;
      this.smoothMid += (targetMid - this.smoothMid) * k;
      this.smoothEnergy += (targetEnergy - this.smoothEnergy) * k;
    }

    _setMood(mood) {
      const normalized = VALID_MOODS.includes(mood) ? mood : "dreamy";
      if (normalized !== this.currentMood) {
        this.prevMood = this.currentMood;
        this.currentMood = normalized;
        this.transition = 0.0;
      }
    }

    draw(ctx, w, h, opts) {
      const now = performance.now();
      const dt = this.lastTs ? Math.min(0.05, (now - this.lastTs) / 1000) : 0.016;
      this.lastTs = now;
      this.time += dt * (opts.isPlaying ? 1.0 : 0.45);

      this._setMood(opts.mood);
      this._updateAudio(opts.analyser, opts.isPlaying, dt);

      if (this.transition < 1.0) {
        this.transition = Math.min(1.0, this.transition + dt * 0.85);
      }

      this.trainX += dt * (opts.isPlaying ? 0.14 : 0.05);
      if (this.trainX > 1.35) this.trainX = -0.45;
      this.carX = (this.carX + dt * 0.18) % 1.4;
      if (opts.isPlaying) this.vinylAngle += dt * 1.15;

      ctx.save();
      ctx.clearRect(0, 0, w, h);

      // Плавный кроссфейд между предыдущей и новой сценой
      if (this.prevMood && this.transition < 1.0) {
        ctx.save();
        ctx.globalAlpha = 1.0;
        this._renderScene(ctx, w, h, this.prevMood, dt, opts.isPlaying);
        ctx.restore();

        ctx.save();
        ctx.globalAlpha = this.transition;
        this._renderScene(ctx, w, h, this.currentMood, dt, opts.isPlaying);
        ctx.restore();
      } else {
        this._renderScene(ctx, w, h, this.currentMood, dt, opts.isPlaying);
      }

      // Деликатная аудио-реактивная полоса спектра по самому низу сцены
      this._drawSubtleSpectrum(ctx, w, h, opts.isPlaying);

      // Лёгкая кинематографичная виньетка
      const vig = ctx.createRadialGradient(w * 0.5, h * 0.5, Math.min(w, h) * 0.28, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
      vig.addColorStop(0, "rgba(0,0,0,0)");
      vig.addColorStop(1, "rgba(0,0,0,0.34)");
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h);

      ctx.restore();
    }

    _drawSubtleSpectrum(ctx, w, h, isPlaying) {
      const bars = 36;
      const span = Math.min(w * 0.42, 320);
      const startX = w - span - 18;
      const baseY = h - 14;
      const gap = 3;
      const bw = (span - (bars - 1) * gap) / bars;

      ctx.save();
      for (let i = 0; i < bars; i++) {
        const val = isPlaying
          ? (this.bins[Math.min(this.bins.length - 1, i)] || 0) / 255
          : 0.06 + 0.04 * Math.sin(this.time * 2.2 + i * 0.4);
        const bh = Math.max(2, val * 28);
        ctx.fillStyle = "rgba(255, 255, 255, 0.32)";
        ctx.fillRect(startX + i * (bw + gap), baseY - bh, bw, bh);
      }
      ctx.restore();
    }

    _grad(ctx, h, stops) {
      const g = ctx.createLinearGradient(0, 0, 0, h);
      for (const [p, c] of stops) g.addColorStop(p, c);
      return g;
    }

    _drawStars(ctx, w, h, maxAlpha = 0.85) {
      for (const s of this.stars) {
        const tw = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(this.time * 1.9 + s.phase));
        ctx.fillStyle = `rgba(255, 252, 240, ${(tw * maxAlpha).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    _drawRain(ctx, w, h, dt, color, slant = -0.18, speedMul = 1.0) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      for (const d of this.rainDrops) {
        d.y += d.speed * speedMul * dt;
        d.x += slant * d.speed * 0.35 * dt;
        if (d.y > 1.05) { d.y = -0.05; d.x = (d.x + 1.13) % 1.0; }
        if (d.x < -0.05) d.x += 1.1;
        const px = d.x * w;
        const py = d.y * h;
        ctx.moveTo(px, py);
        ctx.lineTo(px + slant * d.len, py + d.len);
      }
      ctx.stroke();
    }

    _drawSkyline(ctx, w, h, baseColor, winColor, neonMode = false) {
      for (const b of this.buildings) {
        const bx = b.x * w;
        const bw = b.w * w + 2;
        const bh = b.h * h;
        const by = h - bh;
        ctx.fillStyle = baseColor;
        ctx.fillRect(bx, by, bw, bh);

        // Огоньки в окнах
        const cols = Math.max(2, Math.floor(bw / 10));
        const rows = Math.max(3, Math.floor(bh / 14));
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const hash = Math.sin(b.winSeed + r * 31.7 + c * 17.3) * 43758.5453;
            const frac = hash - Math.floor(hash);
            if (frac > 0.66) {
              const pulse = 0.72 + 0.28 * Math.sin(this.time * 0.7 + frac * 20);
              ctx.fillStyle = winColor;
              ctx.globalAlpha = pulse * (0.65 + this.smoothMid * 0.35);
              ctx.fillRect(bx + 4 + c * 9, by + 6 + r * 12, 4, 6);
            }
          }
        }
        ctx.globalAlpha = 1;

        if (neonMode && b.neon) {
          ctx.fillStyle = b.neon;
          ctx.globalAlpha = 0.55 + this.smoothBass * 0.45;
          ctx.fillRect(bx + bw * 0.15, by + 10, 3, Math.min(34, bh * 0.4));
          ctx.globalAlpha = 1;
        }
      }
    }

    _renderScene(ctx, w, h, mood, dt, isPlaying) {
      switch (mood) {
        case "rainy": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#0f172a"], [0.55, "#1e293b"], [1, "#0b1322"]]);
          ctx.fillRect(0, 0, w, h);

          // Мягкое боке ночных фонарей за мокрым стеклом
          for (const b of this.bokeh) {
            const pulse = 1 + 0.18 * Math.sin(this.time + b.phase) + this.smoothBass * 0.25;
            ctx.fillStyle = b.hue;
            ctx.beginPath();
            ctx.arc(b.x * w, b.y * h, b.r * pulse, 0, Math.PI * 2);
            ctx.fill();
          }

          // Редкая далёкая мягкая вспышка грозы
          if (this.lightning > 0) {
            ctx.fillStyle = `rgba(186, 230, 253, ${(this.lightning * 0.14).toFixed(3)})`;
            ctx.fillRect(0, 0, w, h);
            this.lightning = Math.max(0, this.lightning - dt * 1.8);
          } else if (isPlaying && Math.random() < 0.0025) {
            this.lightning = 1.0;
          }

          this._drawRain(ctx, w, h, dt, "rgba(186, 230, 253, 0.35)", -0.22, 1.05);

          // Медленные капли, стекающие по стеклу
          ctx.fillStyle = "rgba(224, 242, 254, 0.48)";
          for (const g of this.glassDrops) {
            g.y += g.vy * dt * (1 + this.smoothBass);
            if (g.y > 1.05) g.y = -0.04;
            ctx.beginPath();
            ctx.arc(g.x * w, g.y * h, g.r, 0, Math.PI * 2);
            ctx.fill();
          }

          // Тонкая рама окна
          ctx.strokeStyle = "rgba(15, 23, 42, 0.65)";
          ctx.lineWidth = 6;
          ctx.beginPath();
          ctx.moveTo(w * 0.5, 0); ctx.lineTo(w * 0.5, h);
          ctx.moveTo(0, h * 0.58); ctx.lineTo(w, h * 0.58);
          ctx.stroke();
          break;
        }

        case "coffee": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#23150e"], [0.55, "#3b2316"], [1, "#1c100a"]]);
          ctx.fillRect(0, 0, w, h);

          // Тёплый свет лампы кафе
          const lamp = ctx.createRadialGradient(w * 0.72, h * 0.18, 6, w * 0.72, h * 0.25, h * 0.9);
          lamp.addColorStop(0, `rgba(251, 191, 36, ${(0.28 + this.smoothBass * 0.14).toFixed(3)})`);
          lamp.addColorStop(1, "rgba(251, 191, 36, 0)");
          ctx.fillStyle = lamp;
          ctx.fillRect(0, 0, w, h);

          // Боке улицы за стеклом
          for (const b of this.bokeh) {
            ctx.fillStyle = "rgba(253, 186, 116, 0.11)";
            ctx.beginPath();
            ctx.arc(b.x * w, b.y * h * 0.75, b.r * 1.1, 0, Math.PI * 2);
            ctx.fill();
          }

          // Столешница
          ctx.fillStyle = "#1a0f0a";
          ctx.fillRect(0, h * 0.78, w, h * 0.22);

          // Керамическая кружка справа
          const mx = w * 0.74;
          const my = h * 0.66;
          ctx.fillStyle = "#e7dfd3";
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(mx - 22, my, 44, 34, [4, 4, 14, 14]);
          else ctx.rect(mx - 22, my, 44, 34);
          ctx.fill();
          ctx.strokeStyle = "#e7dfd3";
          ctx.lineWidth = 4;
          ctx.beginPath();
          ctx.arc(mx + 22, my + 16, 9, -Math.PI * 0.45, Math.PI * 0.45);
          ctx.stroke();

          // Поднимающийся пар над кружкой
          ctx.strokeStyle = "rgba(255, 247, 237, 0.34)";
          ctx.lineWidth = 2.2;
          for (const st of this.steam) {
            const p = (this.time * 0.24 + st.offset) % 1;
            const sy = my - 6 - p * 82;
            const sx = mx + Math.sin(this.time * 1.8 + st.phase + p * 5) * (7 + p * 12);
            ctx.globalAlpha = Math.sin(p * Math.PI) * (0.45 + this.smoothMid * 0.4);
            ctx.beginPath();
            ctx.arc(sx, sy, 4 + p * 11, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.globalAlpha = 1;
          break;
        }

        case "night": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#090d1f"], [0.55, "#151c3a"], [1, "#0b0f1e"]]);
          ctx.fillRect(0, 0, w, h);
          this._drawStars(ctx, w, h, 0.9);

          // Мягкая луна
          ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
          ctx.beginPath();
          ctx.arc(w * 0.82, h * 0.24, 18 + this.smoothBass * 3, 0, Math.PI * 2);
          ctx.fill();

          this._drawSkyline(ctx, w, h, "#0e1326", "#fbbf24", false);

          // Бегущие фары ночных машин внизу
          const cx = (this.carX - 0.2) * w;
          const hl = ctx.createRadialGradient(cx, h - 8, 2, cx, h - 8, 55);
          hl.addColorStop(0, "rgba(251, 191, 36, 0.55)");
          hl.addColorStop(1, "rgba(251, 191, 36, 0)");
          ctx.fillStyle = hl;
          ctx.fillRect(cx - 55, h - 40, 110, 40);
          break;
        }

        case "tokyo": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#120c29"], [0.55, "#1e1b4b"], [1, "#0f172a"]]);
          ctx.fillRect(0, 0, w, h);
          this._drawStars(ctx, w, h, 0.55);
          this._drawSkyline(ctx, w, h, "#0f1026", "#fde047", true);

          // Эстакада и едущий ночной поезд Токио
          const bridgeY = h * 0.72;
          ctx.fillStyle = "#090a18";
          ctx.fillRect(0, bridgeY, w, 7);
          const tx = this.trainX * w;
          const trainW = Math.min(260, w * 0.34);
          ctx.fillStyle = "#1e293b";
          ctx.fillRect(tx, bridgeY - 22, trainW, 20);
          // Светящиеся окна вагона
          ctx.fillStyle = `rgba(254, 240, 138, ${(0.72 + this.smoothBass * 0.25).toFixed(3)})`;
          for (let ox = 10; ox < trainW - 14; ox += 18) {
            ctx.fillRect(tx + ox, bridgeY - 17, 11, 8);
          }
          // Неоновый блик от поезда
          ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
          ctx.fillRect(tx - 10, bridgeY + 7, trainW + 20, 4);

          this._drawRain(ctx, w, h, dt, "rgba(165, 243, 252, 0.24)", -0.14, 0.9);
          break;
        }

        case "warm": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#3b1d4a"], [0.42, "#9a3412"], [0.75, "#ea580c"], [1, "#431407"]]);
          ctx.fillRect(0, 0, w, h);

          // Большое тёплое закатное солнце
          const sy = h * 0.58;
          const sunR = 46 + this.smoothBass * 10;
          const sg = ctx.createRadialGradient(w * 0.62, sy, 8, w * 0.62, sy, sunR * 2.2);
          sg.addColorStop(0, "rgba(254, 240, 138, 0.95)");
          sg.addColorStop(0.4, "rgba(251, 146, 60, 0.55)");
          sg.addColorStop(1, "rgba(251, 146, 60, 0)");
          ctx.fillStyle = sg;
          ctx.beginPath();
          ctx.arc(w * 0.62, sy, sunR * 2.2, 0, Math.PI * 2);
          ctx.fill();

          // Холмы в перспективе
          ctx.fillStyle = "#451a14";
          ctx.beginPath();
          ctx.moveTo(0, h);
          for (let x = 0; x <= w; x += 24) {
            const y = h * 0.68 + Math.sin(x * 0.008 + 0.5) * 18 + Math.cos(x * 0.015) * 8;
            ctx.lineTo(x, y);
          }
          ctx.lineTo(w, h);
          ctx.fill();

          // Тёплые пылинки в лучах заката
          for (const d of this.dust) {
            const dx = ((d.x + this.time * 0.012) % 1) * w;
            const dy = (d.y + Math.sin(this.time + d.phase) * 0.03) * h;
            ctx.fillStyle = "rgba(254, 243, 199, 0.35)";
            ctx.beginPath();
            ctx.arc(dx, dy, d.r, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case "autumn": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#1f1512"], [0.55, "#431e14"], [1, "#1c0e0a"]]);
          ctx.fillRect(0, 0, w, h);

          // Тёплое свечение камина справа внизу
          const fireR = 95 + this.smoothBass * 35 + Math.sin(this.time * 9) * 6;
          const fg = ctx.createRadialGradient(w * 0.80, h * 0.96, 10, w * 0.80, h * 0.92, fireR * 1.8);
          fg.addColorStop(0, "rgba(251, 146, 60, 0.55)");
          fg.addColorStop(0.5, "rgba(234, 88, 12, 0.22)");
          fg.addColorStop(1, "rgba(234, 88, 12, 0)");
          ctx.fillStyle = fg;
          ctx.fillRect(0, 0, w, h);

          // Взлетающие искры камина
          for (const e of this.embers) {
            e.y -= e.vy * dt;
            if (e.y < 0.22) e.y = 1.02;
            const ex = (e.x + Math.sin(this.time * 2.5 + e.phase) * 0.025) * w;
            ctx.fillStyle = "rgba(253, 186, 116, 0.72)";
            ctx.beginPath();
            ctx.arc(ex, e.y * h, e.r, 0, Math.PI * 2);
            ctx.fill();
          }

          // Медленно падающие осенние листья
          for (const lf of this.leaves) {
            lf.y += lf.vy * dt;
            if (lf.y > 1.06) { lf.y = -0.06; lf.x = (lf.x + 0.37) % 1; }
            const lx = (lf.x + Math.sin(this.time * 1.4 + lf.sway) * 0.03) * w;
            ctx.save();
            ctx.translate(lx, lf.y * h);
            ctx.rotate(this.time * 0.9 + lf.sway);
            ctx.fillStyle = lf.color;
            ctx.globalAlpha = 0.72;
            ctx.beginPath();
            ctx.ellipse(0, 0, lf.size, lf.size * 0.52, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
          break;
        }

        case "forest": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#0b2220"], [0.5, "#133a33"], [1, "#091815"]]);
          ctx.fillRect(0, 0, w, h);

          // Мягкие диагональные лучи утреннего солнца сквозь кроны
          ctx.save();
          for (let i = 0; i < 4; i++) {
            const rx = w * (0.2 + i * 0.22) + Math.sin(this.time * 0.4 + i) * 14;
            const beam = ctx.createLinearGradient(rx, 0, rx + 70, h);
            beam.addColorStop(0, "rgba(254, 249, 195, 0.11)");
            beam.addColorStop(1, "rgba(254, 249, 195, 0)");
            ctx.fillStyle = beam;
            ctx.beginPath();
            ctx.moveTo(rx, 0); ctx.lineTo(rx + 42, 0);
            ctx.lineTo(rx + 120, h); ctx.lineTo(rx + 60, h);
            ctx.closePath();
            ctx.fill();
          }
          ctx.restore();

          // Два слоя силуэтов елей
          for (let layer = 0; layer < 2; layer++) {
            ctx.fillStyle = layer === 0 ? "#0f2e28" : "#071a16";
            const step = layer === 0 ? 44 : 34;
            const baseH = layer === 0 ? h * 0.58 : h * 0.72;
            for (let x = -20; x < w + 30; x += step) {
              const treeH = 42 + ((x * 17) % 36);
              ctx.beginPath();
              ctx.moveTo(x, h);
              ctx.lineTo(x + step * 0.5, baseH - treeH * 0.4);
              ctx.lineTo(x + step, h);
              ctx.closePath();
              ctx.fill();
            }
          }

          // Светлячки / пыльца, пульсирующие в ритм
          for (const ff of this.fireflies) {
            const fx = (ff.x + Math.sin(this.time * ff.speed + ff.phase) * 0.03) * w;
            const fy = (ff.y + Math.cos(this.time * ff.speed * 0.8 + ff.phase) * 0.04) * h;
            const glow = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(this.time * 2.4 + ff.phase)) + this.smoothMid * 0.3;
            ctx.fillStyle = `rgba(190, 242, 100, ${Math.min(1, glow).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(fx, fy, 1.8 + this.smoothBass * 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case "dreamy": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#1e1b4b"], [0.48, "#4c1d95"], [0.82, "#9d4edd"], [1, "#312e81"]]);
          ctx.fillRect(0, 0, w, h);
          this._drawStars(ctx, w, h, 0.8);

          // Мягкая лента северного сияния
          ctx.save();
          ctx.strokeStyle = `rgba(196, 181, 253, ${(0.22 + this.smoothMid * 0.24).toFixed(3)})`;
          ctx.lineWidth = 24;
          ctx.beginPath();
          for (let x = 0; x <= w; x += 20) {
            const y = h * 0.34 + Math.sin(x * 0.009 + this.time * 0.7) * 20;
            if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.restore();

          // Плывущие мягкие облака
          for (const cl of this.clouds) {
            cl.x = (cl.x + cl.speed * dt) % 1.25;
            const cx = (cl.x - 0.15) * w;
            const cy = cl.y * h;
            const cw = cl.w * w;
            ctx.fillStyle = "rgba(255, 241, 242, 0.16)";
            ctx.beginPath();
            ctx.ellipse(cx, cy, cw * 0.5, 16, 0, 0, Math.PI * 2);
            ctx.ellipse(cx - cw * 0.22, cy + 5, cw * 0.32, 12, 0, 0, Math.PI * 2);
            ctx.ellipse(cx + cw * 0.24, cy + 4, cw * 0.30, 12, 0, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case "summer": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#0c4a6e"], [0.46, "#0284c7"], [0.64, "#fbbf24"], [1, "#0369a1"]]);
          ctx.fillRect(0, 0, w, h);

          // Солнце над линией моря
          const sx = w * 0.68, sy = h * 0.56;
          ctx.fillStyle = "rgba(254, 240, 138, 0.9)";
          ctx.beginPath();
          ctx.arc(sx, sy, 26 + this.smoothBass * 6, 0, Math.PI * 2);
          ctx.fill();

          // Анимированные слои волн моря
          for (let l = 0; l < 4; l++) {
            const wy = h * (0.62 + l * 0.10);
            ctx.fillStyle = `rgba(7, 89, 133, ${(0.45 + l * 0.14).toFixed(2)})`;
            ctx.beginPath();
            ctx.moveTo(0, h);
            for (let x = 0; x <= w; x += 18) {
              const dy = Math.sin(x * 0.02 + this.time * (1.2 + l * 0.3) + l) * (4 + l * 1.6);
              ctx.lineTo(x, wy + dy);
            }
            ctx.lineTo(w, h);
            ctx.fill();
          }

          // Солнечная дорожка на воде
          ctx.fillStyle = "rgba(254, 240, 138, 0.26)";
          for (let i = 0; i < 6; i++) {
            const rw = 46 - i * 5 + Math.sin(this.time * 3 + i) * 6;
            ctx.fillRect(sx - rw * 0.5, h * 0.64 + i * 13, rw, 3);
          }
          break;
        }

        case "cyber": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#090418"], [0.55, "#190a36"], [1, "#090616"]]);
          ctx.fillRect(0, 0, w, h);
          this._drawSkyline(ctx, w, h * 0.78, "#0f0724", "#22d3ee", true);

          // Неоновая сетка перспективы внизу
          const hy = h * 0.72;
          ctx.strokeStyle = `rgba(236, 72, 153, ${(0.32 + this.smoothBass * 0.35).toFixed(3)})`;
          ctx.lineWidth = 1;
          for (let i = 0; i < 6; i++) {
            const p = ((i / 6) + (this.time * 0.18) % (1 / 6));
            const y = hy + (p * p) * (h - hy);
            ctx.beginPath();
            ctx.moveTo(0, y); ctx.lineTo(w, y);
            ctx.stroke();
          }
          for (let i = -8; i <= 8; i++) {
            ctx.beginPath();
            ctx.moveTo(w * 0.5 + i * 24, hy);
            ctx.lineTo(w * 0.5 + i * 115, h);
            ctx.stroke();
          }

          this._drawRain(ctx, w, h, dt, "rgba(34, 211, 238, 0.28)", -0.10, 1.25);

          // Тонкие CRT-линии
          ctx.fillStyle = "rgba(0, 0, 0, 0.12)";
          for (let y = 0; y < h; y += 4) ctx.fillRect(0, y, w, 1);
          break;
        }

        case "dawn": {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#1e293b"], [0.38, "#64748b"], [0.72, "#fda4af"], [1, "#fde68a"]]);
          ctx.fillRect(0, 0, w, h);

          // Восходящее мягкое свечение
          const glow = ctx.createRadialGradient(w * 0.5, h * 0.85, 10, w * 0.5, h * 0.85, w * 0.48);
          glow.addColorStop(0, `rgba(254, 240, 138, ${(0.48 + this.smoothBass * 0.16).toFixed(3)})`);
          glow.addColorStop(1, "rgba(254, 240, 138, 0)");
          ctx.fillStyle = glow;
          ctx.fillRect(0, 0, w, h);

          // Слои утренних гор и тумана
          for (let m = 0; m < 2; m++) {
            ctx.fillStyle = m === 0 ? "rgba(51, 65, 85, 0.55)" : "rgba(30, 41, 59, 0.72)";
            ctx.beginPath();
            ctx.moveTo(0, h);
            for (let x = 0; x <= w; x += 30) {
              const y = h * (0.66 + m * 0.10) - Math.abs(Math.sin(x * 0.006 + m * 1.7)) * (42 - m * 14);
              ctx.lineTo(x, y);
            }
            ctx.lineTo(w, h);
            ctx.fill();
          }
          break;
        }

        case "vintage":
        default: {
          ctx.fillStyle = this._grad(ctx, h, [[0, "#1c1917"], [0.5, "#292524"], [1, "#141210"]]);
          ctx.fillRect(0, 0, w, h);

          // Большая вращающаяся виниловая пластинка справа
          const vx = w * 0.74;
          const vy = h * 0.52;
          const vr = Math.min(h * 0.42, 92);

          ctx.save();
          ctx.translate(vx, vy);
          ctx.rotate(this.vinylAngle);

          ctx.fillStyle = "#0c0a09";
          ctx.beginPath();
          ctx.arc(0, 0, vr, 0, Math.PI * 2);
          ctx.fill();

          // Дорожки винила
          ctx.strokeStyle = "rgba(214, 211, 209, 0.12)";
          ctx.lineWidth = 1;
          for (let r = vr * 0.42; r < vr - 4; r += 6) {
            ctx.beginPath();
            ctx.arc(0, 0, r, 0, Math.PI * 2);
            ctx.stroke();
          }

          // Световой блик на виниле
          ctx.fillStyle = "rgba(255, 255, 255, 0.07)";
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.arc(0, 0, vr - 2, -0.45, 0.12);
          ctx.closePath();
          ctx.fill();

          // Яблоко пластинки (пульсирует в бас)
          ctx.fillStyle = "#d97706";
          ctx.beginPath();
          ctx.arc(0, 0, vr * 0.30 + this.smoothBass * 2.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#1c1917";
          ctx.beginPath();
          ctx.arc(0, 0, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();

          // Тонарм проигрывателя
          ctx.save();
          ctx.strokeStyle = "#a8a29e";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(vx + vr + 18, vy - vr + 8);
          ctx.lineTo(vx + vr * 0.56, vy + vr * 0.15);
          ctx.stroke();
          ctx.restore();

          // Винтажные пылинки плёнки
          for (const d of this.dust) {
            if (Math.sin(this.time * 7 + d.phase * 10) > 0.72) {
              ctx.fillStyle = "rgba(254, 243, 199, 0.28)";
              ctx.fillRect(d.x * w, d.y * h, 1.8, 1.8);
            }
          }
          break;
        }
      }
    }
  }

  window.LoFiVisuals = new LoFiVisualEngine();
})();