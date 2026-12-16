/**
 * 12 процедурных аудио-реактивных Canvas-сцен под каждое настроение LoFi Forge.
 */

export function renderVisualScene(eng, ctx, w, h, mood, dt, isPlaying) {
  switch (mood) {
    case "rainy": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#0f172a"], [0.55, "#1e293b"], [1, "#0b1322"]]);
      ctx.fillRect(0, 0, w, h);

      // Мягкое боке ночных фонарей за мокрым стеклом
      for (const b of eng.bokeh) {
        const pulse = 1 + 0.18 * Math.sin(eng.time + b.phase) + eng.smoothBass * 0.25;
        ctx.fillStyle = b.hue;
        ctx.beginPath();
        ctx.arc(b.x * w, b.y * h, b.r * pulse, 0, Math.PI * 2);
        ctx.fill();
      }

      // Редкая далёкая мягкая вспышка грозы
      if (eng.lightning > 0) {
        ctx.fillStyle = `rgba(186, 230, 253, ${(eng.lightning * 0.14).toFixed(3)})`;
        ctx.fillRect(0, 0, w, h);
        eng.lightning = Math.max(0, eng.lightning - dt * 1.8);
      } else if (isPlaying && Math.random() < 0.0025) {
        eng.lightning = 1.0;
      }

      eng._drawRain(ctx, w, h, dt, "rgba(186, 230, 253, 0.35)", -0.22, 1.05);

      // Медленные капли, стекающие по стеклу
      ctx.fillStyle = "rgba(224, 242, 254, 0.48)";
      for (const g of eng.glassDrops) {
        g.y += g.vy * dt * (1 + eng.smoothBass);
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
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#23150e"], [0.55, "#3b2316"], [1, "#1c100a"]]);
      ctx.fillRect(0, 0, w, h);

      // Тёплый свет лампы кафе
      const lamp = ctx.createRadialGradient(w * 0.72, h * 0.18, 6, w * 0.72, h * 0.25, h * 0.9);
      lamp.addColorStop(0, `rgba(251, 191, 36, ${(0.28 + eng.smoothBass * 0.14).toFixed(3)})`);
      lamp.addColorStop(1, "rgba(251, 191, 36, 0)");
      ctx.fillStyle = lamp;
      ctx.fillRect(0, 0, w, h);

      // Боке улицы за стеклом
      for (const b of eng.bokeh) {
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
      for (const st of eng.steam) {
        const p = (eng.time * 0.24 + st.offset) % 1;
        const sy = my - 6 - p * 82;
        const sx = mx + Math.sin(eng.time * 1.8 + st.phase + p * 5) * (7 + p * 12);
        ctx.globalAlpha = Math.sin(p * Math.PI) * (0.45 + eng.smoothMid * 0.4);
        ctx.beginPath();
        ctx.arc(sx, sy, 4 + p * 11, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      break;
    }

    case "night": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#090d1f"], [0.55, "#151c3a"], [1, "#0b0f1e"]]);
      ctx.fillRect(0, 0, w, h);
      eng._drawStars(ctx, w, h, 0.9);

      // Мягкая луна
      ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
      ctx.beginPath();
      ctx.arc(w * 0.82, h * 0.24, 18 + eng.smoothBass * 3, 0, Math.PI * 2);
      ctx.fill();

      eng._drawSkyline(ctx, w, h, "#0e1326", "#fbbf24", false);

      // Бегущие фары ночных машин внизу
      const cx = (eng.carX - 0.2) * w;
      const hl = ctx.createRadialGradient(cx, h - 8, 2, cx, h - 8, 55);
      hl.addColorStop(0, "rgba(251, 191, 36, 0.55)");
      hl.addColorStop(1, "rgba(251, 191, 36, 0)");
      ctx.fillStyle = hl;
      ctx.fillRect(cx - 55, h - 40, 110, 40);
      break;
    }

    case "tokyo": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#120c29"], [0.55, "#1e1b4b"], [1, "#0f172a"]]);
      ctx.fillRect(0, 0, w, h);
      eng._drawStars(ctx, w, h, 0.55);
      eng._drawSkyline(ctx, w, h, "#0f1026", "#fde047", true);

      // Эстакада и едущий ночной поезд Токио
      const bridgeY = h * 0.72;
      ctx.fillStyle = "#090a18";
      ctx.fillRect(0, bridgeY, w, 7);
      const tx = eng.trainX * w;
      const trainW = Math.min(260, w * 0.34);
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(tx, bridgeY - 22, trainW, 20);
      // Светящиеся окна вагона
      ctx.fillStyle = `rgba(254, 240, 138, ${(0.72 + eng.smoothBass * 0.25).toFixed(3)})`;
      for (let ox = 10; ox < trainW - 14; ox += 18) {
        ctx.fillRect(tx + ox, bridgeY - 17, 11, 8);
      }
      // Неоновый блик от поезда
      ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
      ctx.fillRect(tx - 10, bridgeY + 7, trainW + 20, 4);

      eng._drawRain(ctx, w, h, dt, "rgba(165, 243, 252, 0.24)", -0.14, 0.9);
      break;
    }

    case "warm": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#3b1d4a"], [0.42, "#9a3412"], [0.75, "#ea580c"], [1, "#431407"]]);
      ctx.fillRect(0, 0, w, h);

      // Большое тёплое закатное солнце
      const sy = h * 0.58;
      const sunR = 46 + eng.smoothBass * 10;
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
      for (const d of eng.dust) {
        const dx = ((d.x + eng.time * 0.012) % 1) * w;
        const dy = (d.y + Math.sin(eng.time + d.phase) * 0.03) * h;
        ctx.fillStyle = "rgba(254, 243, 199, 0.35)";
        ctx.beginPath();
        ctx.arc(dx, dy, d.r, 0, Math.PI * 2);
        ctx.fill();
      }
      break;
    }

    case "autumn": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#1f1512"], [0.55, "#431e14"], [1, "#1c0e0a"]]);
      ctx.fillRect(0, 0, w, h);

      // Тёплое свечение камина справа внизу
      const fireR = 95 + eng.smoothBass * 35 + Math.sin(eng.time * 9) * 6;
      const fg = ctx.createRadialGradient(w * 0.80, h * 0.96, 10, w * 0.80, h * 0.92, fireR * 1.8);
      fg.addColorStop(0, "rgba(251, 146, 60, 0.55)");
      fg.addColorStop(0.5, "rgba(234, 88, 12, 0.22)");
      fg.addColorStop(1, "rgba(234, 88, 12, 0)");
      ctx.fillStyle = fg;
      ctx.fillRect(0, 0, w, h);

      // Взлетающие искры камина
      for (const e of eng.embers) {
        e.y -= e.vy * dt;
        if (e.y < 0.22) e.y = 1.02;
        const ex = (e.x + Math.sin(eng.time * 2.5 + e.phase) * 0.025) * w;
        ctx.fillStyle = "rgba(253, 186, 116, 0.72)";
        ctx.beginPath();
        ctx.arc(ex, e.y * h, e.r, 0, Math.PI * 2);
        ctx.fill();
      }

      // Медленно падающие осенние листья
      for (const lf of eng.leaves) {
        lf.y += lf.vy * dt;
        if (lf.y > 1.06) { lf.y = -0.06; lf.x = (lf.x + 0.37) % 1; }
        const lx = (lf.x + Math.sin(eng.time * 1.4 + lf.sway) * 0.03) * w;
        ctx.save();
        ctx.translate(lx, lf.y * h);
        ctx.rotate(eng.time * 0.9 + lf.sway);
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
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#0b2220"], [0.5, "#133a33"], [1, "#091815"]]);
      ctx.fillRect(0, 0, w, h);

      // Мягкие диагональные лучи утреннего солнца сквозь кроны
      ctx.save();
      for (let i = 0; i < 4; i++) {
        const rx = w * (0.2 + i * 0.22) + Math.sin(eng.time * 0.4 + i) * 14;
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
      for (const ff of eng.fireflies) {
        const fx = (ff.x + Math.sin(eng.time * ff.speed + ff.phase) * 0.03) * w;
        const fy = (ff.y + Math.cos(eng.time * ff.speed * 0.8 + ff.phase) * 0.04) * h;
        const glow = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(eng.time * 2.4 + ff.phase)) + eng.smoothMid * 0.3;
        ctx.fillStyle = `rgba(190, 242, 100, ${Math.min(1, glow).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(fx, fy, 1.8 + eng.smoothBass * 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
      break;
    }

    case "dreamy": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#1e1b4b"], [0.48, "#4c1d95"], [0.82, "#9d4edd"], [1, "#312e81"]]);
      ctx.fillRect(0, 0, w, h);
      eng._drawStars(ctx, w, h, 0.8);

      // Мягкая лента северного сияния
      ctx.save();
      ctx.strokeStyle = `rgba(196, 181, 253, ${(0.22 + eng.smoothMid * 0.24).toFixed(3)})`;
      ctx.lineWidth = 24;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 20) {
        const y = h * 0.34 + Math.sin(x * 0.009 + eng.time * 0.7) * 20;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Плывущие мягкие облака
      for (const cl of eng.clouds) {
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
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#0c4a6e"], [0.46, "#0284c7"], [0.64, "#fbbf24"], [1, "#0369a1"]]);
      ctx.fillRect(0, 0, w, h);

      // Солнце над линией моря
      const sx = w * 0.68, sy = h * 0.56;
      ctx.fillStyle = "rgba(254, 240, 138, 0.9)";
      ctx.beginPath();
      ctx.arc(sx, sy, 26 + eng.smoothBass * 6, 0, Math.PI * 2);
      ctx.fill();

      // Анимированные слои волн моря
      for (let l = 0; l < 4; l++) {
        const wy = h * (0.62 + l * 0.10);
        ctx.fillStyle = `rgba(7, 89, 133, ${(0.45 + l * 0.14).toFixed(2)})`;
        ctx.beginPath();
        ctx.moveTo(0, h);
        for (let x = 0; x <= w; x += 18) {
          const dy = Math.sin(x * 0.02 + eng.time * (1.2 + l * 0.3) + l) * (4 + l * 1.6);
          ctx.lineTo(x, wy + dy);
        }
        ctx.lineTo(w, h);
        ctx.fill();
      }

      // Солнечная дорожка на воде
      ctx.fillStyle = "rgba(254, 240, 138, 0.26)";
      for (let i = 0; i < 6; i++) {
        const rw = 46 - i * 5 + Math.sin(eng.time * 3 + i) * 6;
        ctx.fillRect(sx - rw * 0.5, h * 0.64 + i * 13, rw, 3);
      }
      break;
    }

    case "cyber": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#090418"], [0.55, "#190a36"], [1, "#090616"]]);
      ctx.fillRect(0, 0, w, h);
      eng._drawSkyline(ctx, w, h * 0.78, "#0f0724", "#22d3ee", true);

      // Неоновая сетка перспективы внизу
      const hy = h * 0.72;
      ctx.strokeStyle = `rgba(236, 72, 153, ${(0.32 + eng.smoothBass * 0.35).toFixed(3)})`;
      ctx.lineWidth = 1;
      for (let i = 0; i < 6; i++) {
        const p = ((i / 6) + (eng.time * 0.18) % (1 / 6));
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

      eng._drawRain(ctx, w, h, dt, "rgba(34, 211, 238, 0.28)", -0.10, 1.25);

      // Тонкие CRT-линии
      ctx.fillStyle = "rgba(0, 0, 0, 0.12)";
      for (let y = 0; y < h; y += 4) ctx.fillRect(0, y, w, 1);
      break;
    }

    case "dawn": {
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#1e293b"], [0.38, "#64748b"], [0.72, "#fda4af"], [1, "#fde68a"]]);
      ctx.fillRect(0, 0, w, h);

      // Восходящее мягкое свечение
      const glow = ctx.createRadialGradient(w * 0.5, h * 0.85, 10, w * 0.5, h * 0.85, w * 0.48);
      glow.addColorStop(0, `rgba(254, 240, 138, ${(0.48 + eng.smoothBass * 0.16).toFixed(3)})`);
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
      ctx.fillStyle = eng._grad(ctx, h, [[0, "#1c1917"], [0.5, "#292524"], [1, "#141210"]]);
      ctx.fillRect(0, 0, w, h);

      // Большая вращающаяся виниловая пластинка справа
      const vx = w * 0.74;
      const vy = h * 0.52;
      const vr = Math.min(h * 0.42, 92);

      ctx.save();
      ctx.translate(vx, vy);
      ctx.rotate(eng.vinylAngle);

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
      ctx.arc(0, 0, vr * 0.30 + eng.smoothBass * 2.5, 0, Math.PI * 2);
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
      for (const d of eng.dust) {
        if (Math.sin(eng.time * 7 + d.phase * 10) > 0.72) {
          ctx.fillStyle = "rgba(254, 243, 199, 0.28)";
          ctx.fillRect(d.x * w, d.y * h, 1.8, 1.8);
        }
      }
      break;
    }
  }
}
