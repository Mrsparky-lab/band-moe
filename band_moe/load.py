"""Load a released model folder in ExLlamaV3 with the settings our results were measured with."""
import json
import os


def load(model_dir, experts=None, context=40960, guess_ahead=True, confidence=0.6, chunk=1024, parallel=1,
         experts_on_card="auto"):
    """-> generator, tokenizer, stop token ids.

    experts: "1.5bit" or "2bit"; only needed when both are in the model folder.

    guess_ahead uses the model's own MTP head: up to 7 tokens ahead, stopping when it is less than
    `confidence` sure. Output stays the model's own; it costs about 1 GB and speeds up code most.

    experts_on_card: "auto" puts as many experts on the card as fit and keeps the rest in system memory; a number sets the GiB,
    "all" never splits. Answers do not depend on it, only speed does.

    parallel: how many answers may be written side by side; they share `context`. All experts must then be on the card."""
    import band_moe
    import torch
    from band_moe import plugin
    if parallel > 1 and not os.environ.get("BAND_MOE_TEST_PARALLEL_SPLIT"):     # the variable is for our own tests
        if experts_on_card not in ("auto", "all"):
            raise ValueError("--parallel with a part of the experts in system memory has not been tested: leave one of the two out")
        experts_on_card = "all"
    # Settings for several answers at once, measured on a 12 GB card and on a DGX Spark. rows: guesses and answers checked in one
    # step, all together; without this limit 12 GB is not enough. few: from how many rows on the prompt kernels take over.
    large = torch.cuda.get_device_properties(0).total_memory > 20 * 2**30
    rows = 0 if parallel == 1 else 48 if large else 16
    plugin.MAX_FEW = 64 if parallel > 1 and large else 8
    band_moe.install(experts, experts_on_card, context, guess_ahead)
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
    try:
        model.load(progressbar=True)
        if guess_ahead:
            draft.load(progressbar=False)
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        if parallel > 1:
            raise RuntimeError("the model does not fit: --parallel needs all experts on the card. Try the 1.5-bit build, a shorter "
                               "--context, or leave --parallel out") from e
        raise
    tokenizer = Tokenizer.from_config(config)
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=chunk,
                          max_batch_size=parallel, draft_max_rows=rows, **extra)
    with open(os.path.join(model_dir, "generation_config.json")) as f:
        eos = json.load(f)["eos_token_id"]      # two end markers; config.json names only one
    stops = sorted({tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])})
    return generator, tokenizer, stops


def prompt_ids(tokenizer, messages, thinking="low"):
    """thinking: off, low, or another effort level of the model's own chat template."""
    options = {"enable_thinking": False} if thinking == "off" else {"reasoning_effort": thinking}
    text = tokenizer.hf_render_chat_template(messages, add_generation_prompt=True, **options)
    return text, tokenizer.encode(text, encode_special_tokens=True, add_bos=False)
