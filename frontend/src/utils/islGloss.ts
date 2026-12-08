import { HUMAN_ISL_DATABASE } from '../components/HumanSignAvatar';

// Multi-word conversational expressions replaced in-place while preserving surrounding clauses
export const ISL_IDIOMS: { pattern: RegExp; tokens: string[] }[] = [
  { pattern: /\b(HOW\s+ARE\s+YOU|HOW\s+ARE\s+U|HOW\s+R\s+U|HOW\s+DO\s+YOU\s+DO)\b/gi, tokens: ['HOW_ARE_YOU'] },
  { pattern: /\b(GOOD\s+MORNING)\b/gi, tokens: ['GOOD_MORNING'] },
  { pattern: /\b(GOOD\s+NIGHT)\b/gi, tokens: ['GOOD_NIGHT'] },
  { pattern: /\b(THANK\s+YOU\s+SO\s+MUCH|THANK\s+YOU\s+VERY\s+MUCH|THANKS\s+A\s+LOT|THANK\s+YOU)\b/gi, tokens: ['THANK_YOU'] },
  { pattern: /\b(NICE\s+TO\s+MEET\s+YOU|GLAD\s+TO\s+MEET\s+YOU|PLEASURE\s+TO\s+MEET\s+YOU)\b/gi, tokens: ['FRIEND', 'HAPPY', 'MEET'] },
  { pattern: /\b(I\s+LOVE\s+YOU|LOVE\s+YOU)\b/gi, tokens: ['LOVE'] },
  { pattern: /\b(EXCUSE\s+ME)\b/gi, tokens: ['EXCUSE_ME'] },
  { pattern: /\b(YOU\s+ARE\s+WELCOME|YOU'RE\s+WELCOME|NO\s+PROBLEM|DON'T\s+MENTION\s+IT|DONT\s+MENTION\s+IT)\b/gi, tokens: ['WELCOME'] },
  { pattern: /\b(HAPPY\s+BIRTHDAY)\b/gi, tokens: ['HAPPY', 'FRIEND'] },
  { pattern: /\b(WHAT\s+TIME\s+IS\s+IT|WHAT\s+IS\s+THE\s+TIME|WHAT\s+TIME)\b/gi, tokens: ['TIME', 'WHAT'] },
  { pattern: /\b(WHAT\s+IS\s+YOUR\s+NAME|WHAT'S\s+YOUR\s+NAME|WHATS\s+YOUR\s+NAME)\b/gi, tokens: ['YOU', 'NAME', 'WHAT'] },
  { pattern: /\b(SIGN\s+LANGUAGE)\b/gi, tokens: ['SIGN'] },
];

// Single word synonyms to canonical ISL sign database tokens
export const WORD_SYNONYMS: Record<string, string> = {
  HI: 'HELLO',
  HEY: 'HELLO',
  GREETINGS: 'HELLO',
  NAMASKAR: 'NAMASTE',
  VANAKKAM: 'NAMASTE',
  PRANAM: 'NAMASTE',
  THANKS: 'THANK_YOU',
  THANK: 'THANK_YOU',
  NEED: 'WANT',
  REQUIRE: 'WANT',
  NOT: 'NOT',
  NEVER: 'NOT',
  NO: 'NO',
  CANNOT: 'NOT',
  BEVERAGE: 'WATER',
  MEAL: 'FOOD',
  HUNGRY: 'FOOD',
  DRINKING: 'DRINK',
  EATING: 'EAT',
  DOC: 'DOCTOR',
  PHYSICIAN: 'DOCTOR',
  NURSE: 'DOCTOR',
  CLINIC: 'HOSPITAL',
  AMBULANCE: 'HOSPITAL',
  HOUSE: 'HOME',
  RESIDENCE: 'HOME',
  CLASS: 'SCHOOL',
  COLLEGE: 'SCHOOL',
  NOW: 'TODAY',
  PRESENT: 'TODAY',
  JOY: 'HAPPY',
  GLAD: 'HAPPY',
  CHEERFUL: 'HAPPY',
  SORROW: 'SAD',
  UNHAPPY: 'SAD',
  CRY: 'SAD',
  SLEEPING: 'SLEEP',
  GOING: 'GO',
  COMING: 'COME',
  STUDYING: 'STUDY',
  WORKING: 'WORK',
  WRITING: 'WRITE',
  EXHAUSTED: 'TIRED',
  HURT: 'PAIN',
  HURTS: 'PAIN',
  ACHE: 'PAIN',
  SICK: 'PAIN',
  PEACEFUL: 'PEACE',
  CALM: 'PEACE',
  MOM: 'MOTHER',
  DAD: 'FATHER',
  MOTHER: 'MOTHER',
  FATHER: 'FATHER',
  BROTHER: 'BROTHER',
  SISTER: 'SISTER',
  PARENTS: 'FAMILY',
  CALL: 'PHONE',
  TELEPHONE: 'PHONE',
  MOBILE: 'PHONE',
  RESTROOM: 'BATHROOM',
  TOILET: 'BATHROOM',
  WASHROOM: 'BATHROOM',
  CASH: 'MONEY',
  RUPEES: 'RUPEES',
  RUPEE: 'RUPEES',
  STUDY: 'STUDY',
  READING: 'BOOK',
  PILLS: 'MEDICINE',
  TABLETS: 'MEDICINE',
  URGENT: 'EMERGENCY',
  HELPING: 'HELP',
  I: 'ME',
  MY: 'MY',
  MINE: 'ME',
  MYSELF: 'ME',
  YOU: 'YOU',
  YOUR: 'YOU',
  YOURS: 'YOU',
  YOURSELF: 'YOU',
  WE: 'WE',
  US: 'WE',
  OUR: 'WE',
};

// Auxiliary English stop words omitted in authentic Indian Sign Language
export const ISL_OMIT_WORDS = new Set([
  'IS', 'AM', 'ARE', 'WAS', 'WERE', 'BE', 'BEEN', 'BEING',
  'A', 'AN', 'THE', 'OF', 'TO', 'IN', 'ON', 'AT', 'FOR', 'WITH',
  'AND', 'OR', 'BUT', 'IT', 'THAT', 'THIS', 'SO', 'VERY', 'MUCH', 'REALLY', 'JUST',
  'DO', 'DOES', 'DID', 'WILL', 'WOULD', 'CAN', 'COULD', 'SHALL', 'SHOULD',
]);

/** Convert English text into ordered ISL gloss tokens with SOV syntax and fingerspelling fallback. */
export function convertEnglishToISLGloss(text: string): { glossTokens: string[]; words: string[] } {
  const trimmed = text.trim();
  if (!trimmed) return { glossTokens: [], words: [] };

  let processed = trimmed
    .replace(/\b(DON'T|DOESN'T|DIDN'T|WON'T)\b/gi, 'NOT')
    .replace(/\b(CAN'T|CANNOT)\b/gi, 'NOT')
    .replace(/[^\w\s]/g, ' ')
    .toUpperCase();
  for (const idiom of ISL_IDIOMS) {
    processed = processed.replace(idiom.pattern, ` ${idiom.tokens.join(' ')} `);
  }

  const rawWords = processed.split(/\s+/).filter(Boolean);
  if (rawWords.length === 0) return { glossTokens: [], words: [] };

  const filteredWords = rawWords.filter((w) => !ISL_OMIT_WORDS.has(w));
  const activeWords = filteredWords.length > 0 ? filteredWords : rawWords;

  const timeWords: string[] = [];
  const whWords: string[] = [];
  const negWords: string[] = [];
  const coreWords: string[] = [];
  const TIME_SET = new Set(['TODAY', 'TOMORROW', 'YESTERDAY', 'NOW', 'MORNING', 'AFTERNOON', 'EVENING', 'NIGHT']);
  const WH_SET = new Set(['WHAT', 'WHERE', 'WHEN', 'WHY', 'HOW', 'WHO', 'WHICH']);
  const NEG_SET = new Set(['NOT', 'NO', 'NEVER', 'CANNOT']);

  for (const w of activeWords) {
    if (WH_SET.has(w)) {
      whWords.push(w);
    } else if (NEG_SET.has(w)) {
      negWords.push(w);
    } else if (TIME_SET.has(w)) {
      timeWords.push(w);
    } else {
      coreWords.push(w);
    }
  }

  const orderedWords = [...timeWords, ...coreWords, ...whWords, ...negWords];
  const glossTokens: string[] = [];

  for (const rawWord of orderedWords) {
    const mapped = WORD_SYNONYMS[rawWord] || rawWord;

    if (HUMAN_ISL_DATABASE[mapped]) {
      glossTokens.push(mapped);
    } else {
      for (const ch of mapped) {
        if (/^[A-Z0-9]$/.test(ch)) {
          glossTokens.push(ch);
        }
      }
    }
  }

  return { glossTokens, words: rawWords };
}
