import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import set_init

class Net(nn.Module):
    def __init__(self, s_dim, a_dim):
        super(Net, self).__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.hidn_dim = 200
        self.lstm_dim = 200

        self.layer00 = nn.Linear(self.s_dim, self.hidn_dim)
        self.layer01 = nn.Linear(self.hidn_dim, self.hidn_dim)
        self.layer02 = nn.Linear(self.hidn_dim, self.hidn_dim)
        self.layer10 = nn.Linear(self.hidn_dim, self.hidn_dim)

        self.actor0 = nn.Linear(self.hidn_dim, self.hidn_dim)

        # 高斯分布（连续光强变化）
        self.actor_mu = nn.Linear(self.hidn_dim, a_dim)  # 用于产生策略动作概率（高斯分布）的均值mu
        self.actor_sigma = nn.Linear(self.hidn_dim, a_dim)  # 用于产生策略动作概率（高斯分布）方差sigma

        # # 两点分布（0和1光强变化）
        # self.actor_p = nn.Linear(self.hidn_dim, a_dim)  # 用于产生策略动作概率（两点分布）的取1(on)的概率p


        self.critic0 = nn.Linear(self.hidn_dim, self.hidn_dim)
        self.critic_value = nn.Linear(self.hidn_dim, 1)  # 用于产生critic值以评价策略优劣

        # 高斯分布（连续光强变化）
        set_init([self.layer00, self.layer01, self.layer02, self.layer10, self.critic0, self.actor0,
                  self.actor_mu, self.actor_sigma, self.critic_value])

        # # 两点分布（0和1光强变化）
        # self.set_init([self.layer00, self.layer01, self.layer02, self.layer10, self.critic0, self.actor0,
        #                self.actor_p, self.critic_value])


    def forward(self, x):
        # print(x)
        layer00_x = F.relu(self.layer00(x))
        layer01_x = F.relu(self.layer01(layer00_x))
        layer02_x = F.relu(self.layer02(layer01_x))
        layer10_x = F.relu(self.layer10(layer02_x))

        actor_x = F.relu(self.actor0(layer10_x))

        # 高斯分布（连续光强变化）
        mu = 0.5 * F.softshrink(self.actor_mu(actor_x))
        # soften the output of the action value
        # saturate the activation of non-zero action


        sigma = F.softplus(self.actor_sigma(actor_x)) + 0.00001

        # # 两点分布（0和1光强变化）
        # p = F.softplus(self.actor_p(actor_x)) + 0.00001  # Softplus的作用主要是约束神经元输出恒大于0，可以用在一些必须为正的量的映射上，比如标准差

        critic_x = F.relu(self.critic0(layer10_x))
        values = self.critic_value(critic_x)

        return mu, sigma, values
        # return p, values





