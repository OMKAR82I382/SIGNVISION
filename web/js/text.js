// Word building and suggestions. Same rules as src/suggestions.py.

export class Suggestions {
  constructor({ words, phrases }) {
    this.words = words;
    this.phrases = phrases;
  }

  get(buffer, committed, limit = 4) {
    const prefix = buffer.trim().toUpperCase();
    if (prefix) return this.words.filter((w) => w.startsWith(prefix)).slice(0, limit);
    const context = committed.join(' ').toUpperCase().split(/\s+/).filter(Boolean);
    for (let n = Math.min(4, context.length); n > 0; n--) {
      const key = context.slice(-n).join(' ');
      if (Object.hasOwn(this.phrases, key)) return this.phrases[key].slice(0, limit);
    }
    return context.length ? [] : ['HELLO', 'I', 'PLEASE', 'THANK YOU'].slice(0, limit);
  }
}

export class Composer {
  words = [];
  buffer = '';

  // Returns newly finished words, so they can be spoken.
  gesture(raw) {
    const label = raw.toUpperCase();
    if (label === 'SPACE' || label === 'ENTER') return this.commit();
    if (label === 'DELETE' || label === 'BACKSPACE') { this.backspace(); return ''; }
    if (label === 'CLEAR') { this.clear(); return ''; }
    if (/^[A-Z0-9]$/.test(label)) { this.buffer += label; return ''; }
    const before = this.commit();
    this.words.push(label);
    return [before, label].filter(Boolean).join(' ');
  }

  commit() {
    const text = this.buffer.trim();
    if (text) this.words.push(text);
    this.buffer = '';
    return text;
  }

  choose(suggestion) {
    if (!suggestion) return '';
    this.buffer = '';
    this.words.push(...suggestion.split(' '));
    return suggestion;
  }

  backspace() {
    if (this.buffer) this.buffer = this.buffer.slice(0, -1);
    else if (this.words.length) this.buffer = this.words.pop().slice(0, -1);
  }

  clear() {
    this.words = [];
    this.buffer = '';
  }

  get text() {
    return [...this.words, this.buffer].filter(Boolean).join(' ');
  }
}
