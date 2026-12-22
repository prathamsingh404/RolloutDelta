import numpy as np


def pixels(image, s, i, channel=0):
    v = s.value("brightness", i)
    noise = s.value("noise", i)
    cover = s.value("occlusion", i)
    if not (v or noise or cover):
        return image
    x = image.astype(float) * (1 + v)
    if noise:
        x += np.random.default_rng([s.seed, i, channel]).normal(0, 255 * noise, x.shape)
    x[:, : round(x.shape[1] * cover)] = 0
    return np.rint(x).clip(0, 255).astype(np.uint8)


def delay(history, s, i, kind):
    j = i - int(s.value(kind + "_delay", i))
    if kind == "action" and (bound := int(s.value("action_jitter", i))):
        j -= int(np.random.default_rng([s.seed, i, 741]).integers(bound + 1))
    if j < 0 and kind == "action":
        return np.zeros_like(history[0])
    return history[max(0, j)]


def control(commands, s, i, bound):
    a = delay(commands, s, i, "action").copy()
    a[: min(6, len(a))] *= 1 + s.value("gain", i)
    return np.clip(a, -bound, bound)


def language(instruction, s, i):
    return ("please " + instruction) if s.value("paraphrase", i) else instruction
