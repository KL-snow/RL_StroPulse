import argparse
import torch
import torch.multiprocessing as mp
import math, os, json
import numpy as np


from utils import Counter, file_path, load_net, save_net
from sss4a3c_env import SSS_Environment
from shared_optim import SharedRMSprop, NewSharedRMSprop, SharedAdam
from model import Net
from train_nn import train

os.environ["OMP_NUM_THREADS"] = "1"  # OpenMP库并行计算线程数=1
parser = argparse.ArgumentParser(description='A3C-PPO')

# Env parameters
parser.add_argument('--tau', type=float, default=1e-4, metavar='τ', help='time of evolution')
parser.add_argument('--dt', type=float, default=1/(50*500*1e3), metavar='dt', help='interval of control field(t)')



# RL parameters
parser.add_argument('--seed', type=int, default=2327, help='Random seed')
parser.add_argument('--share-seed', type=bool, default=False, help='Sharing seed')
parser.add_argument('--num-processes', type=int, default=8, metavar='N', help='Number of training async agents (does not include single validation agent)')
parser.add_argument('--max-ep', type=int, default=500, metavar='STEPS', help='Number of training steps')
parser.add_argument('--update-iter', type=int, metavar='STEPS', help='Max number of partion of forward steps for A3C before update')
parser.add_argument('--max-ep-step', type=int, default=3000, metavar='LENGTH', help='Maximum episode length')
parser.add_argument('--gamma', type=float, default=0.9, metavar='γ', help='Discount factor')
parser.add_argument('--lr', type=float, default=1e-4, metavar='η', help='Learning rate')
parser.add_argument('--lr-decay', type=float, default=0.99, metavar='α', help='Learning rate decay factor')
parser.add_argument('--entropy-weight', type=float, default=1e-3, metavar='β', help='Entropy regularisation weight')
parser.add_argument('--clip-gradient-norm', type=bool, default=True, metavar='grad_norm_on_off', help='Gradient L2 normalisation')
parser.add_argument('--max-gradient-norm', type=float, default=40, metavar='grad_norm', help='Gradient L2 normalisation')
parser.add_argument('--td-weight', type=float, default=1.0, metavar='V', help='Entropy regularisation weight')
parser.add_argument('--ppo-N', type=int, default=10, metavar='PPON', help='PPO iteration(update) number')
parser.add_argument('--ppo-epsilon', type=float, default=0.12, metavar='epsilon', help='PPO clip parameter')
parser.add_argument('--ppo-decay', default=False, type=bool, help='Linearly decay ppo epsilon to 0')
parser.add_argument('--load-old', default=False, help='Train from old network')

if __name__ == "__main__":

    args = parser.parse_args()
    args.update_iter = round(args.tau / args.dt)

    # make directory
    if not os.path.exists('Vk'):
        os.mkdir('Vk')
    if not os.path.exists('Net'):
        os.mkdir('Net')
    if not os.path.exists('Log'):
        os.mkdir('Log')
    if not os.path.exists('Process'):
        os.mkdir('Process')

    # init env
    Env_paras = {"tau": args.tau,
                 "dt": args.dt,
                 }
    print('args: ', args)

    # Optimizer # global optimizer
    RMSPparas = {"lr": args.lr,
                 "alpha": args.lr_decay,
                 "eps": 1e-8
                 }

    NRepeat = 1

    for i in range(NRepeat):
        NO = i + 1
        # main process initialize torch seed
        args.seed += 10*NO
        torch.manual_seed(args.seed)

        genv = SSS_Environment(**Env_paras)  # Global Enviorment
        gnet = Net(genv.n_states, genv.n_actions)  # global network
        if args.load_old:
            try:
                gnet = load_net(gnet, args.theta, args.tau, NO)
            except FileNotFoundError:
                print('train from scratch')
                None
        gnet.share_memory()         # share the global parameters in multiprocessing
        #opt = NewSharedRMSprop(gnet.parameters(), **RMSPparas)
        #opt.share_memory()
        Adamparas = {"lr": args.lr}
        opt = SharedAdam(gnet.parameters(), **Adamparas)

        global_ep, res_queue = Counter(), mp.Queue() # <<< 'i': integer; 'd': double
        res_queue.empty()
        # Parallel Training
        processes = []
        for rank in range(1, args.num_processes+1):
            p = mp.Process(target=train, args=( global_ep, res_queue, args, opt, gnet, genv, NO ),
                            name=rank)
            p.start()
            processes.append(p)

            # record episode reward to plot
            res = []
            qes = []
            while True:
                r = res_queue.get()
                if r is not None:
                    res.append(r[0])
                    qes.append(r[1])
                else:
                    break
            print('max', max(qes))
            # Clean up
            for p in processes:
                p.terminate()
                p.join()

            qes_name = 'NO%i-qes.json' % (NO)
            esdata = {'NO': NO, 'QES': qes, 'RES': res}
            with open(file_path('Process/' + qes_name), 'w') as fl:  # save vk
                fl.write(json.dumps(esdata))
                fl.flush()
                fl.close()

            save_net(gnet, args.dt, NO)



        import matplotlib.pyplot as plt

        plt.style.use('seaborn-bright')
        plt.plot(qes, 'r')
        plt.show()
        plt.plot(res, 'g')
        plt.show()








