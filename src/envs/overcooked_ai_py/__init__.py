from gymnasium import register

register(
    id="Overcooked-v0",
    entry_point="envs.overcooked_ai_py.mdp.overcooked_env:Overcooked",
)
