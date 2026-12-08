import { describe, expect, it, vi } from 'vitest';
import { ApiService } from '../src/services/apiService';

describe('ApiService', () => {
  it('normalizes trailing slash in setBaseUrl', () => {
    const original = ApiService.getBaseUrl();
    ApiService.setBaseUrl('http://127.0.0.1:8000///');
    expect(ApiService.getBaseUrl()).toBe('http://127.0.0.1:8000');
    ApiService.setBaseUrl(original);
  });

  it('parses successful fetchModels response', async () => {
    const payload = { models: [{ id: 'realsign', name: 'Alphabet', type: 'streaming_alphabet', classes_count: 26, input_dim: 126, is_ready: true, description: 'test' }], default_model: 'realsign' };
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify(payload), { status: 200, headers: { 'Content-Type': 'application/json' } })
    );

    const res = await ApiService.fetchModels();
    expect(res.default_model).toBe('realsign');
    expect(res.models[0].is_ready).toBe(true);
  });

  it('propagates JSON error detail on HTTP failure', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: 'Invalid vector dimension' }), {
        status: 400,
        statusText: 'Bad Request',
        headers: { 'Content-Type': 'application/json' },
      })
    );

    await expect(ApiService.checkHealth()).rejects.toThrow('Invalid vector dimension');
  });
});
