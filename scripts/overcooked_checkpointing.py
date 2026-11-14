"""Suite-scoped final checkpoint state for repeatable Overcooked continuation."""
import gzip
import json
from pathlib import Path
import random

import numpy as np
import torch

_INSTALLED = False
_ACTIVE = {}


def signature(args):
    keys = ('env','env_args','seed','learner','mac','agent','n_agents','n_actions',
            'state_shape','hidden_dim','use_rnn','obs_last_action','obs_agent_id',
            'obs_individual_obs','common_reward','reward_scalarisation',
            'standardise_rewards','standardise_returns','gamma','lr','entropy_coef','maca')
    return {k: getattr(args,k) for k in keys if hasattr(args,k)}


def capture(learner, timestep):
    targets = {}
    for name in ('target_critic','target_mixer'):
        if hasattr(learner,name):targets[name]=getattr(learner,name).state_dict()
    for name in ('target_mac','old_mac'):
        if hasattr(learner,name):targets[name]=getattr(learner,name).agent.state_dict()
    return dict(version=1, signature=signature(learner.args), timestep=timestep,
        targets=targets, counters={k:getattr(learner,k) for k in (
            'training_steps','last_target_update_step','last_target_update_episode',
            'critic_training_steps') if hasattr(learner,k)},
        moments={k:vars(getattr(learner,k)).copy() for k in ('rew_ms','ret_ms') if hasattr(learner,k)},
        replay=_ACTIVE['buffer'], numpy_rng=np.random.get_state(),
        python_rng=random.getstate(), torch_rng=torch.random.get_rng_state())


def restore(learner, path):
    path=Path(path)
    meta_path=path/'continuation.json'
    if not meta_path.exists():
        raise ValueError(f'Missing complete continuation metadata: {path}')
    meta=json.loads(meta_path.read_text())
    if meta['signature'] != signature(learner.args):
        raise ValueError('Continuation task/seed/learner settings do not match checkpoint')
    with gzip.open(path/'continuation.th.gz','rb') as f:
        state=torch.load(f,map_location='cpu',weights_only=False)
    if state['version']!=1:raise ValueError('Unsupported continuation schema')
    for name,value in state['targets'].items():
        target=getattr(learner,name)
        (target.agent if name in ('target_mac','old_mac') else target).load_state_dict(value)
    for name,value in state['counters'].items():setattr(learner,name,value)
    for name,values in state['moments'].items():
        moments=getattr(learner,name)
        for key,value in values.items():
            setattr(moments,key,value.to(moments.mean.device) if torch.is_tensor(value) else value)
    buffer=_ACTIVE['buffer']
    device=buffer.device
    buffer.__dict__.clear();buffer.__dict__.update(state['replay'].__dict__)
    buffer.to(device)
    np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    torch.random.set_rng_state(state['torch_rng'])
    print(f"Restored complete learner/replay state at {state['timestep']} from {path}",flush=True)


def install():
    global _INSTALLED
    if _INSTALLED:return
    from components.episode_buffer import ReplayBuffer
    from learners.ppo_learner import PPOLearner
    from learners.q_learner import QLearner
    from learners.coma_learner import COMALearner
    import run
    init=ReplayBuffer.__init__
    def init_buffer(self,*args,**kwargs):
        init(self,*args,**kwargs);_ACTIVE['buffer']=self
    ReplayBuffer.__init__=init_buffer
    for cls in (PPOLearner,QLearner,COMALearner):
        original=cls.load_models
        def load(self,path,_load=original):
            _load(self,path)
            restore(self,path)
        cls.load_models=load
    original_save=run.save_checkpoint
    def save(args,learner,logger,timestep):
        if timestep < args.t_max:
            return original_save(args,learner,logger,timestep)
        save_models=learner.save_models
        def final_models(destination):
            save_models(destination)
            state=capture(learner,timestep)
            with gzip.open(Path(destination)/'continuation.th.gz','wb',compresslevel=1) as f:
                torch.save(state,f)
            replay=state['replay']
            meta=dict(version=1,timestep=timestep,signature=state['signature'],
                      replay_episodes=replay.episodes_in_buffer,
                      replay_raw_bytes=sum(t.numel()*t.element_size() for t in replay.data.transition_data.values()),
                      note='Learner, replay and parent RNG restored; subprocess environment RNG restarts.')
            (Path(destination)/'continuation.json').write_text(json.dumps(meta,indent=2))
            print(f'Final continuation state saved at {timestep}',flush=True)
        learner.save_models=final_models
        try:return original_save(args,learner,logger,timestep)
        finally:learner.save_models=save_models
    run.save_checkpoint=save
    _INSTALLED=True
