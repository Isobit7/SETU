import { describe, expect, it } from 'vitest';
import { convertEnglishToISLGloss } from '../src/utils/islGloss';

describe('convertEnglishToISLGloss', () => {
  it('returns empty arrays for blank input', () => {
    expect(convertEnglishToISLGloss('')).toEqual({ glossTokens: [], words: [] });
    expect(convertEnglishToISLGloss('   \n\t  ')).toEqual({ glossTokens: [], words: [] });
  });

  it('maps multi-word idioms in-place without losing surrounding clauses', () => {
    const res = convertEnglishToISLGloss('Hello! How are you?');
    expect(res.glossTokens).toContain('HELLO');
    expect(res.glossTokens).toContain('HOW_ARE_YOU');
  });

  it('moves WH-question words to clause end (ISL SOV syntax) and maps synonyms', () => {
    const res = convertEnglishToISLGloss('Where is the hospital?');
    expect(res.glossTokens).toEqual(['HOSPITAL', 'WHERE']);

    const needWater = convertEnglishToISLGloss('I need water and food');
    expect(needWater.glossTokens).toEqual(['ME', 'WANT', 'WATER', 'FOOD']);
  });

  it('fingerspells unknown proper nouns character-by-character', () => {
    const res = convertEnglishToISLGloss('Zoran');
    expect(res.glossTokens).toEqual(['Z', 'O', 'R', 'A', 'N']);
  });
});
