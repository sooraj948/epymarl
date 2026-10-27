"""Register the requested five-food task without modifying installed LBF."""

from copy import deepcopy


def ensure_lbf_task(key):
    task = key.split(":", 1)[-1]
    if task != "Foraging-15x15-3p-5f-v3":
        return
    import gymnasium as gym
    import lbforaging  # noqa: F401; registers the native template tasks

    if task not in gym.registry:
        template = gym.spec("Foraging-15x15-3p-4f-v3")
        kwargs = deepcopy(template.kwargs)
        kwargs["max_num_food"] = 5
        gym.register(id=task, entry_point=template.entry_point, kwargs=kwargs)
