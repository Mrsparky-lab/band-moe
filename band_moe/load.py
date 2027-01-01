"""Load a released model folder in ExLlamaV3 with the settings our results were measured with."""
import json
import os


def load(model_dir, experts=None, context=40960, guess_ahead=True, confidence=0.6, chunk=1024, parallel=1):
    """-> generator, tokenizer, stop token ids.

    experts: "1.5bit" or "2bit"; only needed when both are in the model folder.

    guess_ahead uses the model's own MTP head: up to 7 tokens ahead, stopping when it is less than
    `confidence` sure. Output stays the model's own; it costs about 1 GB and speeds up code most.
    parallel: how many answers may be written side by side; they share `context`.
    Guess-ahead then stays at 16 words per step for all together: without that limit, 12 GB is not enough."""
    import band_moe
    band_moe.install(experts)
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    extra = {}
    if guess_ahead:
        history = 16
        cache = Cache(model, max_num_tokens=context, max_history=history)
        draft = Model.from_config(config, component="mtp")
        draft_cache = Cache(draft, max_num_tokens=context, max_history=history)
        extra = dict(draft_model=draft, draft_cache=draft_cache, num_draft_tokens=7, dynamic_draft_tokens=True,
                     draft_confidence=confidence)
    else:
        cache = Cache(model, max_num_tokens=context)
    model.load(progressbar=True)
    if guess_ahead:
        draft.load(progressbar=False)
    tokenizer = Tokenizer.from_config(config)
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=chunk,
                          max_batch_size=parallel, draft_max_rows=16 if parallel > 1 else 0, **extra)
    with open(os.path.join(model_dir, "generation_config.json")) as f:
        eos = json.load(f)["eos_token_id"]      # two end markers; config.json names only one
    stops = sorted({tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])})
    return generator, tokenizer, stops


def prompt_ids(tokenizer, messages, thinking="low"):
    """thinking: off, low, or another effort level of the model's own chat template."""
    options = {"enable_thinking": False} if thinking == "off" else {"reasoning_effort": thinking}
    text = tokenizer.hf_render_chat_template(messages, add_generation_prompt=True, **options)
    return text, tokenizer.encode(text, encode_special_tokens=True, add_bos=False)
