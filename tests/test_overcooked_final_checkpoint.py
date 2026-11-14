"""Round-trip final learner, target, reward-moment and replay state."""
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from components.episode_buffer import EpisodeBatch, ReplayBuffer
from components.transforms import OneHot
from controllers import REGISTRY as controllers
from learners import REGISTRY as learners
from utils.logging import Logger
from overcooked_checkpointing import install
import run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('method', ['mappo','qmix','maca_mappo','coma'])
def test_final_checkpoint_restores_actual_learner_and_replay(tmp_path, method):
    install()
    torch.set_num_threads(1)
    config={}
    for name in ('default.yaml','envs/overcooked_delivery_shaped.yaml',f'algs/{method}.yaml'):
        config.update(yaml.safe_load((ROOT/'src/config'/name).read_text()))
    config.update(n_agents=2,n_actions=6,state_shape=192,episode_limit=2,device='cpu',
        use_cuda=False,seed=1587,batch_size_run=2,batch_size=2,buffer_size=2,t_max=2,
        unique_token=method,local_results_path=str(tmp_path))
    config['env_args']['time_limit']=2
    config['env_args']['seed']=1587
    if method=='maca_mappo':config['maca'].update(n_samples=1,shape_wins=True,mixer_epochs=1)
    args=SimpleNamespace(**config)
    scheme={'state':{'vshape':192},'obs':{'vshape':96,'group':'agents'},
        'actions':{'vshape':(1,),'group':'agents','dtype':torch.long},
        'avail_actions':{'vshape':(6,),'group':'agents','dtype':torch.int},
        'reward':{'vshape':(1,)},'terminated':{'vshape':(1,),'dtype':torch.uint8}}
    groups={'agents':2};pre={'actions':('actions_onehot',[OneHot(6)])}
    logger=Logger(logging.getLogger('checkpoint-test'))
    buffer=ReplayBuffer(scheme,groups,2,3,preprocess=pre)
    batch=EpisodeBatch(scheme,groups,2,3,preprocess=pre)
    batch.update({'state':torch.ones(2,3,192),'obs':torch.ones(2,3,2,96),
                  'reward':torch.full((2,3,1),23.0)})
    buffer.insert_episode_batch(batch)
    mac=controllers[args.mac](buffer.scheme,groups,args)
    model=learners[args.learner](mac,buffer.scheme,logger,args)
    optimiser=model.optimiser if method=='qmix' else model.agent_optimiser
    sum(p.sum() for p in mac.parameters()).backward();optimiser.step();optimiser.zero_grad()
    model.rew_ms.mean.fill_(2);model.rew_ms.var.fill_(3);model.rew_ms.count=99
    if method=='qmix':model.training_steps=47
    else:model.critic_training_steps=47
    target=model.target_mixer if method=='qmix' else model.target_critic
    with torch.no_grad():next(target.parameters()).add_(1)
    expected={k:v.clone() for k,v in target.state_dict().items()}
    checkpoint=run.save_checkpoint(args,model,logger,2)
    assert (checkpoint/'continuation.json').is_file()
    assert (checkpoint/'continuation.th.gz').is_file()
    expected_random=np.random.randint(1_000_000)
    restored_buffer=ReplayBuffer(scheme,groups,2,3,preprocess=pre)
    restored_mac=controllers[args.mac](restored_buffer.scheme,groups,args)
    restored=learners[args.learner](restored_mac,restored_buffer.scheme,logger,args)
    restored.load_models(str(checkpoint))
    assert np.random.randint(1_000_000)==expected_random
    assert restored_buffer.episodes_in_buffer==2
    assert torch.equal(restored_buffer['reward'],buffer['reward'])
    assert float(restored.rew_ms.count)==99
    assert restored.rew_ms.mean.item()==2 and restored.rew_ms.var.item()==3
    actual=restored.target_mixer if method=='qmix' else restored.target_critic
    for k,v in expected.items():assert torch.equal(v,actual.state_dict()[k])
    assert getattr(restored,'training_steps' if method=='qmix' else 'critic_training_steps')==47
    for a,b in zip(model.mac.parameters(),restored.mac.parameters()):assert torch.equal(a,b)
