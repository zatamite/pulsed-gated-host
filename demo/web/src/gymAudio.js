// gymAudio.js — Procedural Web Audio Sound Engine for Living Dual-Fly Gym v10.3
// Zero external audio files. Synthesizes:
//   - Soft sunlit breeze ambience (day) / quiet night crickets (dark)
//   - Dual-layer rain shower + tiny high-Q droplet plinks
//   - Authentic Drosophila melanogaster courtship song (alternating ~35 ms pulse song & ~150 Hz sine hum)
//   - Reactive micro-foley (wing buzz takeoff, looming air whoosh, peach/mold/dust/fend/egg cues)

export class GymAudio {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.masterGain = null;
    this.breezeGain = null;
    this.rainGain = null;
    this.lastSongMs = 0;
    this.songStartMs = 0;
    this.cricketCd = 1.6;
    this.dropletCd = 0.08;
    this.noiseBuf = null;
  }

  _ensureCtx() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.85;
      this.masterGain.connect(this.ctx.destination);

      // Shared 2.5s pink-ish noise buffer (gentler than white noise)
      const len = Math.floor(this.ctx.sampleRate * 2.5);
      this.noiseBuf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = this.noiseBuf.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + w * 0.029;
        b1 = 0.985 * b1 + w * 0.032;
        b2 = 0.950 * b2 + w * 0.048;
        d[i] = (b0 + b1 + b2 + w * 0.08) * 1.1;
      }

      // Continuous sunlit breeze bed
      const breezeSrc = this.ctx.createBufferSource();
      breezeSrc.buffer = this.noiseBuf;
      breezeSrc.loop = true;
      const breezeLP = this.ctx.createBiquadFilter();
      breezeLP.type = 'lowpass';
      breezeLP.frequency.value = 360;
      this.breezeGain = this.ctx.createGain();
      this.breezeGain.gain.value = 0.0;
      breezeSrc.connect(breezeLP).connect(this.breezeGain).connect(this.masterGain);
      breezeSrc.start();

      // Continuous rain patter bed
      const rainSrc = this.ctx.createBufferSource();
      rainSrc.buffer = this.noiseBuf;
      rainSrc.loop = true;
      const rainBP = this.ctx.createBiquadFilter();
      rainBP.type = 'bandpass';
      rainBP.frequency.value = 1320;
      rainBP.Q.value = 0.65;
      this.rainGain = this.ctx.createGain();
      this.rainGain.gain.value = 0.0;
      rainSrc.connect(rainBP).connect(this.rainGain).connect(this.masterGain);
      rainSrc.start();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return true;
  }

  setEnabled(on) {
    this.enabled = !!on;
    if (this.enabled) {
      if (this._ensureCtx()) {
        this.masterGain.gain.setTargetAtTime(0.85, this.ctx.currentTime, 0.05);
      }
    } else if (this.ctx && this.masterGain) {
      this.masterGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.05);
    }
  }

  updateAmbience(dt, darkMode, rainMode) {
    if (!this.enabled || !this.ctx || !this.breezeGain || !this.rainGain) return;
    const now = this.ctx.currentTime;
    const breezeTarget = darkMode ? 0.012 : (rainMode ? 0.020 : 0.028);
    const rainTarget = rainMode ? 0.13 : 0.0;
    this.breezeGain.gain.setTargetAtTime(breezeTarget, now, 0.25);
    this.rainGain.gain.setTargetAtTime(rainTarget, now, 0.18);

    // Subtle rain droplet plinks
    if (rainMode) {
      this.dropletCd -= dt;
      if (this.dropletCd <= 0) {
        this.dropletCd = 0.055 + Math.random() * 0.11;
        this._playDropletPlink();
      }
    }

    // Quiet distant night crickets when dark & dry
    if (darkMode && !rainMode) {
      this.cricketCd -= dt;
      if (this.cricketCd <= 0) {
        this.cricketCd = 1.8 + Math.random() * 1.8;
        this._playCricketChirp();
      }
    }
  }

  _playDropletPlink() {
    const t = this.ctx.currentTime;
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    const f0 = 2200 + Math.random() * 2000;
    o.type = 'sine';
    o.frequency.setValueAtTime(f0, t);
    o.frequency.exponentialRampToValueAtTime(f0 * 0.58, t + 0.032);
    g.gain.setValueAtTime(0.008 + Math.random() * 0.009, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.042);
    o.connect(g).connect(this.masterGain);
    o.start(t);
    o.stop(t + 0.046);
  }

  _playCricketChirp() {
    const t0 = this.ctx.currentTime;
    for (let k = 0; k < 3; k++) {
      const t = t0 + k * 0.055;
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(4180 + Math.random() * 140, t);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.010, t + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.040);
      o.connect(g).connect(this.masterGain);
      o.start(t);
      o.stop(t + 0.045);
    }
  }

  // Authentic Drosophila courtship song: alternates ~1.2s pulse song (35 ms IPI) & sine song (~152 Hz hum)
  playCourtshipSong(nowMs) {
    if (!this.enabled) return;
    if (!this._ensureCtx()) return;
    if (nowMs - this.songStartMs > 2800) this.songStartMs = nowMs;
    const phase = (nowMs - this.songStartMs) % 2400;

    if (phase < 1200) {
      // Pulse song: 35 ms inter-pulse interval bursts of harmonic 175-215 Hz clicks
      if (nowMs - this.lastSongMs < 155) return;
      this.lastSongMs = nowMs;
      const t0 = this.ctx.currentTime;
      const nPulses = 3 + (Math.random() > 0.5 ? 1 : 0);
      for (let i = 0; i < nPulses; i++) {
        const t = t0 + i * 0.035;
        const bp = this.ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = 220;
        bp.Q.value = 1.6;
        const g = this.ctx.createGain();
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(0.038, t + 0.003);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.022);

        const o1 = this.ctx.createOscillator();
        const o2 = this.ctx.createOscillator();
        const baseF = 175 + Math.random() * 40;
        o1.type = 'triangle'; o1.frequency.setValueAtTime(baseF, t);
        o2.type = 'sine'; o2.frequency.setValueAtTime(baseF * 1.5, t);
        o1.connect(bp); o2.connect(bp);
        bp.connect(g).connect(this.masterGain);
        o1.start(t); o2.start(t);
        o1.stop(t + 0.026); o2.stop(t + 0.026);
      }
    } else {
      // Sine song: smooth undulating 145-160 Hz wing hum
      if (nowMs - this.lastSongMs < 210) return;
      this.lastSongMs = nowMs;
      const t = this.ctx.currentTime;
      const o = this.ctx.createOscillator();
      const lfo = this.ctx.createOscillator();
      const lfoG = this.ctx.createGain();
      const g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(148 + Math.random() * 12, t);
      lfo.frequency.value = 7.5;
      lfoG.gain.value = 4.5;
      lfo.connect(lfoG).connect(o.frequency);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.026, t + 0.04);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
      o.connect(g).connect(this.masterGain);
      o.start(t); lfo.start(t);
      o.stop(t + 0.24); lfo.stop(t + 0.24);
    }
  }

  playWingBuzz(intensity = 1.0) {
    if (!this.enabled || !this._ensureCtx()) return;
    const t = this.ctx.currentTime;
    const o = this.ctx.createOscillator();
    const am = this.ctx.createOscillator();
    const amG = this.ctx.createGain();
    const bp = this.ctx.createBiquadFilter();
    const g = this.ctx.createGain();
    o.type = 'sawtooth';
    o.frequency.setValueAtTime(195 + Math.random() * 24, t);
    o.frequency.exponentialRampToValueAtTime(165, t + 0.16);
    am.frequency.value = 32;
    amG.gain.value = 0.012 * intensity;
    bp.type = 'bandpass';
    bp.frequency.value = 260;
    bp.Q.value = 1.1;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(0.032 * intensity, t + 0.018);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.165);
    am.connect(amG).connect(g.gain);
    o.connect(bp).connect(g).connect(this.masterGain);
    o.start(t); am.start(t);
    o.stop(t + 0.18); am.stop(t + 0.18);
  }

  playLoomWhoosh(kind = 'hand') {
    if (!this.enabled || !this._ensureCtx() || !this.noiseBuf) return;
    const t = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const filt = this.ctx.createBiquadFilter();
    filt.type = 'lowpass';
    const startF = kind === 'dragonfly' ? 420 : (kind === 'spider' ? 280 : 185);
    const endF = kind === 'dragonfly' ? 110 : 48;
    const dur = kind === 'spider' ? 0.36 : 0.56;
    filt.frequency.setValueAtTime(startF, t);
    filt.frequency.exponentialRampToValueAtTime(endF, t + dur);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(kind === 'hand' ? 0.16 : 0.11, t + dur * 0.38);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(filt).connect(g).connect(this.masterGain);
    src.start(t);
    src.stop(t + dur + 0.04);
  }

  playFoley(type) {
    if (!this.enabled || !this._ensureCtx()) return;
    const t = this.ctx.currentTime;
    if (type === 'peach') {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(280, t);
      o.frequency.exponentialRampToValueAtTime(440, t + 0.09);
      g.gain.setValueAtTime(0.045, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11);
      o.connect(g).connect(this.masterGain); o.start(t); o.stop(t + 0.12);
    } else if (type === 'mold') {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.type = 'triangle';
      o.frequency.setValueAtTime(125, t);
      o.frequency.exponentialRampToValueAtTime(62, t + 0.12);
      g.gain.setValueAtTime(0.055, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.14);
      o.connect(g).connect(this.masterGain); o.start(t); o.stop(t + 0.15);
    } else if (type === 'dust' && this.noiseBuf) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuf;
      const hp = this.ctx.createBiquadFilter();
      hp.type = 'highpass'; hp.frequency.value = 1800;
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.055, t + 0.04);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.30);
      src.connect(hp).connect(g).connect(this.masterGain); src.start(t); src.stop(t + 0.32);
    } else if (type === 'fend') {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.type = 'sawtooth';
      o.frequency.setValueAtTime(290, t);
      o.frequency.exponentialRampToValueAtTime(170, t + 0.065);
      g.gain.setValueAtTime(0.025, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.075);
      o.connect(g).connect(this.masterGain); o.start(t); o.stop(t + 0.08);
    } else if (type === 'egg') {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(680, t);
      o.frequency.exponentialRampToValueAtTime(920, t + 0.08);
      g.gain.setValueAtTime(0.022, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11);
      o.connect(g).connect(this.masterGain); o.start(t); o.stop(t + 0.12);
    }
  }
}
