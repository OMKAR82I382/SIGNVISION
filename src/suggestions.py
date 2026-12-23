"""Offline prefix autocomplete and optional phrase suggestions (not generative AI)."""
from pathlib import Path

WORDS = '''HELLO HELP HEY HI HOW HAPPY HAND HAVE HERE HEAR HEART HEALTH HOME HOUSE
I YOU YOUR YES NO OK OKAY PLEASE THANK THANKS WELCOME SORRY GOOD GREAT MORNING
AFTERNOON EVENING NIGHT BYE GOODBYE LOVE LIKE WANT NEED AM ARE IS WAS WERE BE
CAN COULD WOULD SHOULD WILL MAY DO DOES DID NOT KNOW THINK UNDERSTAND LEARN
SIGN LANGUAGE SPEAK TALK COMMUNICATE FRIEND FAMILY MOTHER FATHER BROTHER SISTER
NAME MY ME WE OUR THEY THEM HE SHE IT THIS THAT THESE THOSE WHAT WHERE WHEN WHY
WHO WHICH MUCH MANY MORE LESS AGAIN NOW TODAY TOMORROW YESTERDAY TIME WAIT STOP
START GO COME SEE LOOK LISTEN WATER FOOD EAT DRINK HUNGRY THIRSTY SCHOOL COLLEGE
WORK CLASS TEACHER STUDENT DOCTOR HOSPITAL MEDICINE PAIN HURT EMERGENCY POLICE
CALL PHONE MESSAGE TOILET RESTROOM BUS TRAIN ROAD LEFT RIGHT UP DOWN OPEN CLOSE
ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN FINE WELL NICE MEET NICE
FEEL FEELING TIRED SAD SICK SAFE READY GIVE TAKE MAKE GET FIND LOST MONEY PAY
BUY SHOP BOOK WRITE READ LEARN COMPUTER INDIA ENGLISH MUMBAI OMKAR PROJECT
WORLD WORD SENTENCE HAPPY BIRTHDAY CONGRATULATIONS'''.split()

PHRASES = {
    'HELLO': ['HOW ARE YOU', 'NICE TO MEET YOU', 'GOOD MORNING'],
    'HI': ['HOW ARE YOU', 'NICE TO MEET YOU'],
    'HOW': ['ARE YOU', 'CAN I HELP YOU'],
    'HOW ARE': ['YOU'],
    'I': ['AM FINE', 'NEED HELP', 'LOVE YOU', 'WANT WATER'],
    'I AM': ['FINE', 'HAPPY', 'TIRED'],
    'I NEED': ['HELP', 'WATER', 'A DOCTOR'],
    'I WANT': ['WATER', 'FOOD', 'TO GO HOME'],
    'THANK': ['YOU', 'YOU VERY MUCH'],
    'THANK YOU': ['VERY MUCH'],
    'GOOD': ['MORNING', 'EVENING', 'NIGHT'],
    'PLEASE': ['HELP ME', 'WAIT', 'CALL A DOCTOR'],
    'CAN': ['YOU HELP ME', 'I COME IN'],
    'MY': ['NAME IS'],
    'NICE': ['TO MEET YOU'],
}

class Suggestions:
    def __init__(self, extra_words=None):
        words = WORDS[:]
        if extra_words and Path(extra_words).is_file():
            words.extend(Path(extra_words).read_text(encoding='utf-8').upper().split())
        self.words = list(dict.fromkeys(w for w in words if w.isalpha()))

    def get(self, buffer, committed, limit=4):
        prefix = buffer.strip().upper()
        if prefix:
            return [w for w in self.words if w.startswith(prefix)][:limit]
        context = ' '.join(committed).upper().split()
        for n in range(min(4, len(context)), 0, -1):
            key = ' '.join(context[-n:])
            if key in PHRASES:
                return PHRASES[key][:limit]
        return ['HELLO', 'I', 'PLEASE', 'THANK YOU'][:limit] if not context else []

class Composer:
    def __init__(self):
        self.words = []
        self.buffer = ''

    def gesture(self, label):
        """Return newly committed words for optional speech."""
        label = label.upper()
        if label in ('SPACE','ENTER'):
            return self.commit()
        if label in ('DELETE','BACKSPACE'):
            self.backspace(); return ''
        if label == 'CLEAR':
            self.clear(); return ''
        if len(label) == 1 and label.isalnum():
            self.buffer += label; return ''
        before = self.commit()
        self.words.append(label)
        return ' '.join(filter(None, [before,label]))

    def commit(self):
        text = self.buffer.strip()
        if text: self.words.append(text)
        self.buffer = ''
        return text

    def choose(self, suggestion):
        if not suggestion: return ''
        self.buffer = ''
        self.words.extend(suggestion.split())
        return suggestion

    def backspace(self):
        if self.buffer: self.buffer = self.buffer[:-1]
        elif self.words: self.buffer = self.words.pop()[:-1]

    def clear(self):
        self.words.clear(); self.buffer = ''

    @property
    def text(self):
        return ' '.join(self.words + ([self.buffer] if self.buffer else []))
