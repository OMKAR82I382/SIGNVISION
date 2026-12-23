/* global Hands */
import { CONNECTIONS, handCrop } from './vision.js';
import { loadModel } from './model.js';
import { Composer, Suggestions } from './text.js';

// Same timing rules as src/predict.py.
const COOLDOWN_MS = 650;
const STABLE_FRAMES = 3;
const RELEASE_FRAMES = 3;
const LONG_SIDE = 640; // the desktop app works on 640x480 frames
const HANDS_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/';

const $ = (id) => document.getElementById(id);
const view = $('view');
const screen = view.getContext('2d');
const video = document.createElement('video');
video.playsInline = true;
video.muted = true;
const frame = document.createElement('canvas');
const frameCtx = frame.getContext('2d', { willReadFrequently: true });

const composer = new Composer();
let suggestions;
let choices = [];
let model;
let hands;
let found = [];
let stream = null;
let run = 0; // changes on every start/stop, so an old loop knows to end
let voice = false;
let track;

function resetTracking() {
  track = { last: '', candidate: '', streak: 0, missing: 0, lastTime: 0 };
}

function setStatus(text, tone = '') {
  $('status').textContent = text;
  $('status').dataset.tone = tone;
}

function showPrediction(label, conf) {
  $('letter').textContent = label || '–';
  $('conf').textContent = label ? `${Math.round(conf * 100)}% sure` : 'No sign yet';
  $('letter').classList.toggle('sure', Boolean(label) && conf > model.confidenceThreshold);
}

function speak(text, force = false) {
  if (!text || !('speechSynthesis' in window) || !(voice || force)) return;
  const utterance = new SpeechSynthesisUtterance(text.toLowerCase());
  utterance.lang = 'en';
  utterance.rate = 0.9;
  speechSynthesis.speak(utterance);
}

function refreshText() {
  $('word').textContent = composer.buffer || '\u00a0';
  $('sentence').textContent = composer.text || 'Your sentence appears here.';
  $('sentence').classList.toggle('empty', !composer.text);
  choices = suggestions.get(composer.buffer, composer.words);
  document.querySelectorAll('[data-choice]').forEach((button, i) => {
    button.textContent = choices[i] || '–';
    button.disabled = !choices[i];
  });
}

const actions = {
  start,
  stop,
  space() { speak(composer.commit()); refreshText(); },
  delete() { composer.backspace(); refreshText(); },
  clear() { composer.clear(); window.speechSynthesis?.cancel(); refreshText(); },
  read() { speak(composer.text, true); },
  voice() {
    voice = !voice;
    if (!voice) window.speechSynthesis?.cancel();
    $('voice').textContent = voice ? 'Voice on' : 'Voice off';
    $('voice').setAttribute('aria-pressed', String(voice));
  },
};

function choose(i) {
  if (!choices[i]) return;
  speak(composer.choose(choices[i]));
  refreshText();
}

function showRunning(on) {
  $('start').hidden = on;
  $('stop').hidden = !on;
  $('standby').hidden = on;
}

function cameraError(error) {
  const messages = {
    NotAllowedError: 'Camera access is blocked. Allow the camera for this site in your browser, then try again.',
    NotFoundError: 'No camera was found. Connect one, then try again.',
    NotReadableError: 'Another app is using the camera. Close it, then try again.',
  };
  return messages[error.name] || `The camera could not start: ${error.message}`;
}

async function start() {
  if (stream || !model || $('start').disabled) return;
  const id = ++run;
  $('start').disabled = true;
  setStatus('Starting camera…');
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('this browser only allows the camera on a secure (https) page.');
    }
    const next = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false,
    });
    if (id !== run) { next.getTracks().forEach((t) => t.stop()); return; }
    stream = next;
    video.srcObject = stream;
    stream.getVideoTracks()[0].addEventListener('ended', stop);
    await video.play();
    hands.reset();
    resetTracking();
    showRunning(true);
    setStatus('Show one hand to the camera');
    loop(id);
  } catch (error) {
    stop();
    setStatus(cameraError(error), 'bad');
  } finally {
    $('start').disabled = false;
  }
}

function stop() {
  run++;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  showRunning(false);
  if (model) showPrediction('');
  setStatus('Camera off');
}

async function loop(id) {
  while (id === run) {
    try {
      await step(id);
    } catch (error) {
      if (id !== run) return;
      console.error(error);
      stop();
      setStatus(`Recognition stopped: ${error.message}`, 'bad');
      return;
    }
    await new Promise(requestAnimationFrame);
  }
}

async function step(id) {
  if (!video.videoWidth) return;
  const scale = LONG_SIDE / Math.max(video.videoWidth, video.videoHeight);
  const w = Math.round(video.videoWidth * scale);
  const h = Math.round(video.videoHeight * scale);
  if (frame.width !== w || frame.height !== h) {
    frame.width = w; frame.height = h;
    view.width = w; view.height = h;
  }
  frameCtx.setTransform(-1, 0, 0, 1, w, 0); // mirror, like the desktop app
  frameCtx.drawImage(video, 0, 0, w, h);
  frameCtx.setTransform(1, 0, 0, 1, 0, 0);

  found = [];
  await hands.send({ image: frame });
  if (id !== run) return;
  const seen = found;
  const crop = seen.length
    ? handCrop(frameCtx.getImageData(0, 0, w, h).data, w, h, seen, model.cropPadding, model.imageSize)
    : null;

  let label = '';
  let conf = 0;
  if (crop) {
    const probs = await model.predict(crop.image);
    if (id !== run) return;
    const best = probs.indexOf(Math.max(...probs));
    label = model.labels[best];
    conf = probs[best];
  }
  updateText(label, conf);
  paint(seen, crop?.box, label, conf);
}

function updateText(label, conf) {
  showPrediction(label, conf);
  if (!label) {
    track.missing++;
    track.candidate = '';
    track.streak = 0;
    if (track.missing >= RELEASE_FRAMES) track.last = '';
    setStatus('Show one hand to the camera');
    return;
  }
  track.missing = 0;
  if (conf <= model.confidenceThreshold) {
    track.candidate = '';
    track.streak = 0;
    setStatus('Not sure – adjust your hand');
    return;
  }
  track.streak = label === track.candidate ? track.streak + 1 : 1;
  track.candidate = label;
  setStatus('Hand found', 'good');
  const now = performance.now();
  if (track.streak >= STABLE_FRAMES && label !== track.last && now - track.lastTime >= COOLDOWN_MS) {
    track.last = label;
    track.lastTime = now;
    speak(composer.gesture(label));
    refreshText();
  }
}

function paint(seen, box, label, conf) {
  const { width: w, height: h } = view;
  screen.drawImage(frame, 0, 0);
  screen.lineWidth = 2;
  screen.strokeStyle = '#4affac';
  screen.fillStyle = '#28e5fa';
  for (const hand of seen) {
    screen.beginPath();
    for (const [a, b] of CONNECTIONS) {
      screen.moveTo(hand[a].x * w, hand[a].y * h);
      screen.lineTo(hand[b].x * w, hand[b].y * h);
    }
    screen.stroke();
    for (const p of hand) {
      screen.beginPath();
      screen.arc(p.x * w, p.y * h, 3, 0, Math.PI * 2);
      screen.fill();
    }
  }
  if (box) {
    screen.strokeStyle = '#28e5fa';
    screen.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
    screen.font = 'bold 20px "Segoe UI", system-ui, sans-serif';
    screen.fillText(`${label} ${Math.round(conf * 100)}%`, box[0] + 2, Math.max(22, box[1] - 8));
  }
}

document.addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.dataset.choice) choose(Number(button.dataset.choice));
  else actions[button.dataset.action]?.();
  // After a mouse click, let Space finish a word instead of pressing this again.
  if (event.detail) button.blur();
});

const KEYS = {
  ' ': 'space', enter: 'space', backspace: 'delete', delete: 'delete',
  c: 'clear', r: 'read', v: 'voice', s: 'start', x: 'stop',
};
document.addEventListener('keydown', (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || !model) return;
  const key = event.key.toLowerCase();
  if ((key === ' ' || key === 'enter') && event.target.closest('button, a')) return;
  const pick = /^f?([1-4])$/.exec(key);
  if (pick) choose(Number(pick[1]) - 1);
  else if (KEYS[key] && !event.repeat) actions[KEYS[key]]();
  else if (key === 'backspace' || key === 'delete') actions.delete();
  else return;
  event.preventDefault();
});

async function init() {
  resetTracking();
  if (!window.tf || !window.Hands) {
    throw new Error('the recognition libraries were blocked. Check your internet connection or ad blocker, then reload.');
  }
  hands = new Hands({ locateFile: (file) => HANDS_URL + file });
  hands.setOptions({
    maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.7, minTrackingConfidence: 0.6,
  });
  hands.onResults((results) => { found = results.multiHandLandmarks || []; });
  const words = fetch('data/words.json').then((r) => {
    if (!r.ok) throw new Error('the word list is missing.');
    return r.json();
  });
  const [loaded, list] = await Promise.all([loadModel(), words, hands.initialize()]);
  suggestions = new Suggestions(list);
  model = loaded;
  refreshText();
  document.querySelectorAll('[data-action]').forEach((b) => { b.disabled = false; });
  setStatus('Ready. Start the camera to begin.');
}

init().catch((error) => {
  console.error(error);
  setStatus(`Could not load the app: ${error.message}`, 'bad');
});
