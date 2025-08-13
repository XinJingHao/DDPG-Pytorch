# ===== 模块1：导入依赖 =====
from utils import str2bool, evaluate_policy
from datetime import datetime
from DDPG import DDPG_agent
import gymnasium as gym
import os, shutil
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import time
import pickle
torch.set_num_threads(32)

# ===== 模块2：超参数设置与解析 =====
parser = argparse.ArgumentParser()
parser.add_argument('--dvc', type=str, default='cpu', help='running device: cuda or cpu')
parser.add_argument('--EnvIdex', type=int, default=0, help='PV1, Lch_Cv2, Humanv4, HCv4, BWv3, BWHv3')
parser.add_argument('--write', type=str2bool, default=False, help='Use SummaryWriter to record the training')
parser.add_argument('--render', type=str2bool, default=False, help='Render or Not')
parser.add_argument('--Loadmodel', type=str2bool, default=False, help='Load pretrained model or Not')
parser.add_argument('--ModelIdex', type=int, default=100, help='which model to load')
parser.add_argument('--seed', type=int, default=0, help='random seed')
parser.add_argument('--Max_train_steps', type=int, default=6e4, help='Max training steps')
parser.add_argument('--save_interval', type=int, default=1e5, help='Model saving interval, in steps.')
parser.add_argument('--eval_interval', type=int, default=2e3, help='Model evaluating interval, in steps.')
parser.add_argument('--gamma', type=float, default=0.99, help='Discounted Factor')
parser.add_argument('--net_width', type=int, default=400, help='Hidden net width, s_dim-400-300-a_dim')
parser.add_argument('--a_lr', type=float, default=1e-3, help='Learning rate of actor')
parser.add_argument('--c_lr', type=float, default=1e-3, help='Learning rate of critic')
parser.add_argument('--batch_size', type=int, default=128, help='batch_size of training')
parser.add_argument('--random_steps', type=int, default=5e4, help='random steps before training')
parser.add_argument('--noise', type=float, default=0.1, help='exploring noise')
parser.add_argument('--world_size', type=int, default=1, help='DDP进程数（CPU核数）')
opt = parser.parse_args()
opt.dvc = torch.device(opt.dvc)
# print(opt)

# ===== 模块3：DDP训练主循环 =====
def ddpg_train_ddp(rank, world_size, opt):
    # 1. 初始化进程组
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(opt.seed + rank)  # 每个进程不同seed

    # 2. 环境和模型
    EnvName = ['Pendulum-v1','LunarLanderContinuous-v2','Humanoid-v4','HalfCheetah-v4','BipedalWalker-v3','BipedalWalkerHardcore-v3']
    BrifEnvName = ['PV1', 'LLdV2', 'Humanv4', 'HCv4','BWv3', 'BWHv3']
    env = gym.make(EnvName[opt.EnvIdex])
    eval_env = gym.make(EnvName[opt.EnvIdex])
    opt.state_dim = env.observation_space.shape[0]
    opt.action_dim = env.action_space.shape[0]
    opt.max_action = float(env.action_space.high[0])

    # 进程内batch_size调整
    local_batch_size = opt.batch_size // world_size
    opt.batch_size = local_batch_size

    if not os.path.exists('model') and rank == 0: os.mkdir('model')
    agent = DDPG_agent(**vars(opt))
    agent.actor = DDP(agent.actor)
    if opt.Loadmodel and rank == 0: agent.load(BrifEnvName[opt.EnvIdex], opt.ModelIdex)

    # 加载经验池
    if os.path.exists('buffer.pkl'):
        with open('buffer.pkl', 'rb') as f:
            agent.replay_buffer = pickle.load(f)
    else:
        raise FileNotFoundError("buffer.pkl not found! 请先运行采集经验脚本。")

    # 3. 日志
    if opt.write and rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        timenow = str(datetime.now())[0:-10]
        timenow = ' ' + timenow[0:13] + '_' + timenow[-2::]
        writepath = 'runs/{}'.format(BrifEnvName[opt.EnvIdex]) + timenow
        if os.path.exists(writepath): shutil.rmtree(writepath)
        writer = SummaryWriter(log_dir=writepath)

    # 4. 训练主循环
    total_steps = opt.random_steps
    if rank == 0: last_time = time.time()
    while total_steps < opt.Max_train_steps:
        s, info = env.reset(seed=opt.seed + rank)
        done = False
        while not done:
            if total_steps < opt.random_steps:
                a = env.action_space.sample()
            else:
                a = agent.select_action(s, deterministic=False)
            s_next, r, dw, tr, info = env.step(a)
            done = (dw or tr)
            agent.replay_buffer.add(s, a, r, s_next, dw)
            s = s_next
            total_steps += 1
            # print(total_steps)
            if total_steps >= opt.random_steps:
                agent.train()
            if total_steps % opt.eval_interval == 0 and rank == 0:
                ep_r = evaluate_policy(eval_env, agent, turns=3)
                if opt.write: writer.add_scalar('ep_r', ep_r, global_step=total_steps)
                print(f'EnvName:{BrifEnvName[opt.EnvIdex]}, Steps: {int(total_steps/1000)}k, Episode Reward:{ep_r}')
            if total_steps % opt.save_interval == 0 and rank == 0:
                agent.save(BrifEnvName[opt.EnvIdex], int(total_steps/1000))
            if total_steps % 2000 == 0 and rank == 0:
                now = time.time()
                print(f"Rank {rank} Steps: {int(total_steps/1000)}k, Time: {now - last_time:.2f} seconds")
                last_time = now
    env.close()
    eval_env.close()
    dist.destroy_process_group()

if __name__ == "__main__":
    print(opt)
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    mp.spawn(
        ddpg_train_ddp, 
        args=(opt.world_size, opt), 
        nprocs=opt.world_size, 
        join=True)