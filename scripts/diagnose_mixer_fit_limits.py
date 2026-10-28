"""Fixed-teacher offline checks of mixer levels, optimization, data and width."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_paths import ROOT, create_run_directory, describe_jobs
from plot_mixer_prediction_errors import return_group, write_csv

sys.path.insert(0, str(ROOT/"src"))
from maca.config import MACAConfig
from modules.critics.centralV import CentralVCritic
from modules.maca_adapter import EPyMARLScorer


def frozen_dataset(source):
    manifest = json.loads(Path(source["manifest"]).read_text())
    args = SimpleNamespace(**manifest["config"])
    folder = Path(source["manifest"]).parents[2]/"models"/Path(source["manifest"]).parent.name
    snapshot = max((p for p in folder.iterdir() if p.name.isdigit()), key=lambda p:int(p.name))
    weights = torch.load(snapshot/"critic.th", map_location="cpu", weights_only=True)
    state = torch.load(snapshot/"maca_state.th", map_location="cpu", weights_only=False)
    saved = state["adapter"]
    config = MACAConfig.from_env_name(source["task"])
    config.__dict__.update(saved["config"])
    assert config.occupancy_level_input
    critic = CentralVCritic({"state":{"vshape":config.n_agents*config.obs_dim_flat}}, args)
    critic.load_state_dict(weights);critic.eval().requires_grad_(False)
    scorer = EPyMARLScorer(critic, config)
    scorer.set_reward_normalization(*saved["reward_moments"])
    records = list(saved["buffer"].loss_buffer)+list(saved["buffer"].win_buffer)
    x, y, historical, returns, boards, ages = [], [], [], [], [], []
    for record in records:
        food = [float(np.sum(s["food_grid"])) for s in record.states]+[float(np.sum(record.final_state["food_grid"]))]
        # Native normalized LBF team reward equals removed food / initial food.
        rewards = -np.diff(food)/food[0]
        assert np.isclose(rewards.sum(), record.env_reward, atol=1e-6)
        assert np.all(rewards >= 0)
        x.append(record.joint_signature)
        y.append(scorer.advantage_score(record.states, rewards))
        historical.append(record.target);returns.append(record.env_reward)
        public = {"food_grid":np.asarray(record.states[0]["food_grid"]).tolist(),
                  "players":[{"position":list(map(int,p["position"])),"level":int(p["level"])}
                             for p in record.states[0]["players"]]}
        boards.append(hashlib.sha256(json.dumps(public,sort_keys=True).encode()).hexdigest())
        ages.append(saved["episodes"]-record.episode)
    source.update(snapshot=str(snapshot), snapshot_step=int(snapshot.name),
        critic_sha256=hashlib.sha256((snapshot/"critic.th").read_bytes()).hexdigest(),
        reward_moments=list(saved["reward_moments"]), buffered_records=len(records),
        fit_buffer_size=[len(saved["buffer"].loss_buffer),len(saved["buffer"].win_buffer)])
    return np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32),np.asarray(historical),np.asarray(returns),boards,ages,config


def split_indices(returns, boards):
    rng=np.random.default_rng(42);test=[];train=[]
    # Whole initial boards stay on one side, with outcome stratification.
    by_board=defaultdict(list)
    for i,board in enumerate(boards):by_board[board].append(i)
    by_group=defaultdict(list)
    for board,indices in by_board.items():by_group[return_group(returns[indices[0]])].append(board)
    for group,keys in sorted(by_group.items()):
        keys=list(rng.permutation(keys));count=max(1,round(.2*len(keys))) if len(keys)>1 else 0
        for j,board in enumerate(keys):
            (test if j<count else train).extend(by_board[board])
    rng.shuffle(train);rng.shuffle(test)
    assert not {boards[i] for i in train}&{boards[i] for i in test}
    return np.asarray(train),np.asarray(test)


def make_net(dim,widths,seed):
    torch.manual_seed(seed)
    a,b=widths
    return nn.Sequential(nn.Linear(dim,a),nn.BatchNorm1d(a),nn.ReLU(),
                         nn.Linear(a,b),nn.BatchNorm1d(b),nn.ReLU(),nn.Linear(b,1))


def predict(net,x):
    net.eval()
    with torch.no_grad():return net(torch.as_tensor(x)).flatten().numpy()


def fit_case(x,y,train,test,condition,seed,level_count):
    levels,epochs,widths,small = {
        "No levels / 20 epochs":(False,20,(128,64),False),
        "Levels / 20 epochs":(True,20,(128,64),False),
        "Levels / 100 epochs":(True,100,(128,64),False),
        "Levels / 200 records":(True,100,(128,64),True),
        "Levels / wider / 100 epochs":(True,100,(256,128),False),
    }[condition]
    features=x if levels else x[:,:-level_count]
    used=train[:200] if small else train
    net=make_net(features.shape[1],widths,seed)
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(seed+100)
    loader=DataLoader(TensorDataset(torch.as_tensor(features[used]),torch.as_tensor(y[used])),
                      batch_size=64,shuffle=True,generator=generator)
    # Hold optimizer-step count fixed for the reduced-data comparison.
    updates=epochs*int(np.ceil(len(train)/64))
    done=0
    while done<updates:
        net.train()
        for batch,target in loader:
            if len(batch)<2:continue
            optimizer.zero_grad();loss=nn.functional.mse_loss(net(batch).flatten(),target)
            loss.backward();optimizer.step();done+=1
            if done==updates:break
    train_prediction=predict(net,features[used]);test_prediction=predict(net,features[test])
    return dict(condition=condition,initialization_seed=seed,levels=levels,widths=str(widths),
                train_records=len(used),held_out_records=len(test),optimizer_steps=updates,
                train_mse=float(np.mean((train_prediction-y[used])**2)),
                held_out_mse=float(np.mean((test_prediction-y[test])**2)),
                held_out_mae=float(np.mean(np.abs(test_prediction-y[test])))),test_prediction


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    inventory=json.loads(args.sources.read_text())
    selected=[s for s in inventory if s["levels"] and s["seed"]==(2875 if "8x8" in s["task"] else 1587)]
    assert len(selected)==2
    jobs=[dict(method="offline-mixer-fit",seed=s["seed"],budget_steps=s["budget"],
               command=["--config=maca_mappo","standardise_rewards=True"]) for s in selected]
    output=args.output or create_run_directory(ROOT/"results/mixer_fit_diagnostics",describe_jobs(jobs,["8x8_3p2f","10x10_3p3f"]))
    output.mkdir(parents=True,exist_ok=True)
    conditions=["No levels / 20 epochs","Levels / 20 epochs","Levels / 100 epochs",
                "Levels / 200 records","Levels / wider / 100 epochs"]
    results=[];drift=[]
    for source in selected:
        x,y,old,returns,boards,ages,c=frozen_dataset(source)
        train,test=split_indices(returns,boards)
        np.savez_compressed(output/("8x8_dataset.npz" if "8x8" in source["task"] else "10x10_dataset.npz"),
            x=x,frozen_target=y,historical_target=old,env_return=returns,train=train,test=test,age_episodes=ages)
        for group in ["Zero","Partial","Full"]:
            indices=np.array([i for i,r in enumerate(returns) if return_group(r)==group],dtype=int)
            if not len(indices):continue
            residual=y[indices]-old[indices]
            drift.append(dict(task=source["task"],return_group=group,n=len(indices),
                stored_vs_frozen_mse=float(np.mean(residual**2)),stored_vs_frozen_mae=float(np.mean(abs(residual))),
                mean_record_age_episodes=float(np.mean(np.asarray(ages)[indices]))))
        for condition in conditions:
            for seed in [0,1,2]:
                result,prediction=fit_case(x,y,train,test,condition,seed,c.n_agents+c.n_food)
                result.update(task=source["task"],run_seed=source["seed"])
                results.append(result)
                print(source["task"],condition,seed,"train",round(result["train_mse"],5),
                      "test",round(result["held_out_mse"],5),flush=True)
        write_csv(output/"fits.csv",results);write_csv(output/"stored_target_drift.csv",drift)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
    summaries=[]
    for ax,source in zip(axes,selected):
        means=[];ses=[]
        for condition in conditions:
            rows=[r for r in results if r["task"]==source["task"] and r["condition"]==condition]
            values=np.asarray([r["held_out_mse"] for r in rows]);means.append(values.mean());ses.append(values.std(ddof=1)/np.sqrt(3))
            summaries.append(dict(task=source["task"],condition=condition,
                mean_train_mse=float(np.mean([r["train_mse"] for r in rows])),
                mean_held_out_mse=float(values.mean()),held_out_se=float(ses[-1])))
        ax.bar(np.arange(5),means,yerr=ses,capsize=3,color=["#64748B","#2563EB","#0891B2","#D97706","#7C3AED"])
        ax.set(xticks=np.arange(5),xticklabels=["No levels\n20 epochs","Levels\n20 epochs","Levels\n100 epochs","Levels\n200 records*","Wider\n100 epochs"],
               ylabel="Held-out factual score MSE",title=source["task"].split("Foraging-")[-1].removesuffix("-v3"))
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("Fixed buffered trajectories, one frozen teacher, identical held-out split\n"
        "Mean ± SE across 3 network initializations; *200 records uses the same optimizer steps as 100 epochs on all training data",fontsize=12)
    fig.savefig(output/"held_out_fit_comparison.png",dpi=180);fig.savefig(output/"held_out_fit_comparison.pdf");plt.close(fig)
    write_csv(output/"summary.csv",summaries)
    (output/"metadata.json").write_text(json.dumps(dict(sources=selected,held_out_split_seed=42,
        initialization_seeds=[0,1,2],teacher="frozen snapshot critic and reward moments; saved trajectories relabeled",
        rewards="removed food / initial food; checked against saved environment return",
        limitations="One saved buffer and one teacher per task; replay-distribution holdout, not a policy-learning ablation. Fits start from fresh weights, unlike online warm starts.",
        policy_training_performed=False),indent=2)+"\n")
    print("OUTPUT",output,flush=True)


if __name__=="__main__":main()
