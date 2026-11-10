"""Register requested task extensions without modifying installed LBF."""

from copy import deepcopy


def ensure_lbf_task(key):
    task = key.split(":", 1)[-1]
    extensions = {
        "Foraging-4s-15x15-4p-3f-v3": ("Foraging-15x15-4p-3f-v3", {"sight": 4}),
        "Foraging-15x15-3p-5f-v3": ("Foraging-15x15-3p-4f-v3", {"max_num_food": 5}),
        "Foraging-20x20-4p-3f-v3": ("Foraging-15x15-4p-3f-v3",
                                      {"field_size": (20, 20), "sight": 20}),
    }
    if task not in extensions:
        return
    import gymnasium as gym
    import lbforaging  # noqa: F401; registers the native template tasks

    if task not in gym.registry:
        source, overrides = extensions[task]
        template = gym.spec(source)
        kwargs = deepcopy(template.kwargs)
        kwargs.update(overrides)
        gym.register(id=task, entry_point=template.entry_point, kwargs=kwargs)
