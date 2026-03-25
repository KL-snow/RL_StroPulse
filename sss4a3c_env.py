import numpy as np

# Basic parameters
D = 0.14
tau = 6e-7

Delta = 2*np.pi*(-1.2)*1e9
Delta13 = 2*np.pi*(423.60)*1e6
Delta23 = 2*np.pi*(266.65)*1e6
Omega = 2*np.pi*(500)*1e3
OmegaL = 2*np.pi*500*1e3
Nat = 1*1e11
wavelength = 780*(1e-9)
Power = 2*10*(1e-3)
Gamma = 2*np.pi*6.07*(1e6)
A = np.pi*(7*(1e-3)/2)**2
T1 = 1/(16.3*(Power*D*1e3)+7.3)
T2 = 10*(1e-3)/(np.abs(Delta/(-2*np.pi*2.3*(1e9)))**2)
sigmaJx = -1
sigmaSx = -1
sigmaInner = (1 / 2) * sigmaJx * (1 - sigmaSx)
TC = 36e-6
gam20 = 0
gam21 = 0
c = 3e8


# Other parameters
Phi = Power / ((1.05e-34)*2*np.pi*(3e8)/wavelength)
T = 2*np.pi/Omega
Nm = int(tau/T)
dt = T/500
a1 = (np.sqrt(2.0)/100)*(-15/(1-Delta13/Delta) - 25/(1-Delta23/Delta) + 140)
a2 = (np.sqrt(2.0)/40)*(1/(1-Delta13/Delta) - 5/(1-Delta23/Delta) + 4)
zeta2 = 6*a2/a1
Jx = 2*Nat
Sx = Phi/2
a = -a1*(Gamma*wavelength*wavelength)/(8*A*Delta*2*np.pi)
kappa = a*np.sqrt(Sx*Jx)
gamma_sw = (1/2)*zeta2*(kappa**2)
gamma_inner = (2/3)*(-a)*Phi*zeta2


class SSS_Environment():
    def __init__(self, tau, dt):
        print('--- ---')
        print('env init')
        super(SSS_Environment, self).__init__()

        self.thetaL = np.linspace(0, 2 * np.pi, 101)
        self.tau = tau  # 演化时长tau
        self.dt = dt
        self.interval = round(float(tau/dt))  #
        self.tt = 6e-4  # tt<=tau
        self.tL = np.linspace(0, self.tau, int(self.tau / self.dt) + 1)
        self.tlist = np.arange(0, tau + dt, dt)

        # init control of stro_light
        np.random.seed(1)
        # stro1 = np.random.binomial(1, 0.5, self.interval)  # 生成长度跟演化步数相同的随机频闪array（元素均为0或1，生成0或1的概率都是0.5）
        stro1_with_amp = 1 - np.random.rand(self.interval)   # 生成长度跟演化步数相同的一个随机频闪高度（即光强大小可以变化）的array,高度是[0,1]之间的浮点数
        self.maxvk = 2
        self.resvkmax = 0.9
        self.resvkmin = 0.9
        self.stro = stro1_with_amp

        self.n_states = 3 # <<< state: [V_xx, V_pp, V_xp], s_dim=3
        self.n_actions = 1  # <<< 虽然on, off一共2种动作，但是使用actor的NN输出的参数是一个高斯分布/两点分布的参数：参数的维度是action维度
        # 如果用连续的频闪光，则应该输出一个1维高斯分布的mu和sigma参数，这样我们就获得了关于action的一个高斯分布，用这个高斯分布来告诉我们应该怎么做在连续变化的光强下动作；
        # 如果用仅有on(1)和off(0)的频闪光，则应该用NN拟合输出一个1维两点分布的参数p，其中p是取1（on）的概率，off是取0（off）的概率
        self.counter = 0  # mark the *position in evolution

        self.state = np.zeros([3, self.interval + 1])  # <<< state: [[V_xx(t=0), V_pp(t=0), V_xp(t=0)],...,[V_xx(t=tau), V_pp(t=tau), V_xp(t=tau)]]
        # 新建两种state，用于储存no_control和regular_control的state值
        self.state_nocon = np.zeros([3, self.interval + 1])  # <<< state: [[V_xx(t=0), V_pp(t=0), V_xp(t=0)],...,[V_xx(t=tau), V_pp(t=tau), V_xp(t=tau)]]
        self.state_regcon = np.zeros([3, self.interval + 1])  # <<< state: [[V_xx(t=0), V_pp(t=0), V_xp(t=0)],...,[V_xx(t=tau), V_pp(t=tau), V_xp(t=tau)]]
        # t=0时刻的3种control情况下的state值都初始化成[0.5, 0.5, 0]
        self.init_state()

        # 两种控制情况下获得的<时间平均压缩度>比较标准，用于计算reward
        self.sqtm_nocon_bl = self.sqtm_without_control()
        # sqnon_bl = self.sqtm_without_control()
        self.sqtm_regcon_bl = self.sqtm_regular_control()
        # sqreg_bl = self.sqtm_regular_control()


        # regular频闪光形式
        self.reg_stro = self.regular_phiLC()
        # reg_stro = self.reg_stro




    def init_state(self):
        """刷新t=0时刻的state值"""
        self.state[:, 0] = np.array([0.5, 0.5, 0])  # t=0时刻：[V_xx(t=0), V_pp(t=0), V_xp(t=0)] = [0.5, 0.5, 0]
        self.state_nocon[:, 0] = np.array([0.5, 0.5, 0])
        self.state_regcon[:, 0] = np.array([0.5, 0.5, 0])

    def store_state(self, index, time_idx, new_value):
        """用于将state里的某个元素的旧值更新成新值"""
        self.state[index, time_idx] = new_value

    def store_state_nocon(self, index, time_idx, new_value):
        """用于将state里的某个元素的旧值更新成新值"""
        self.state_nocon[index, time_idx] = new_value

    def store_state_regcon(self, index, time_idx, new_value):
        """用于将state里的某个元素的旧值更新成新值"""
        self.state_regcon[index, time_idx] = new_value


    def reset(self):
        """刷新self.counter,并且返回t=0时刻的state值"""
        self.counter = 0
        state = np.array([0.5, 0.5, 0])

        return state  # state in the first time interval



    def sqtm_without_control(self):
        """计算连续光情况下的每个时间步下的<时间平均压缩度>并返回一个array"""
        no_control_baseline = np.arange(self.interval+1, dtype=float)
        no_control_baseline[0] = 1e-6
        self.evo_without_control(0, self.tau)
        # noncon = self.state_nocon
        for i in range(self.interval):
            cur_t = (i+1)*self.dt
            cur_state = self.state_nocon[:, i+1]
            no_control_baseline[i+1] = self.squeeze_fuction_tm(cur_t, cur_state)
        return no_control_baseline

    def sqtm_regular_control(self):
        """计算通常频闪光情况下的每个时间步下的<时间平均压缩度>并返回一个array"""
        reg_control_baseline = np.arange(self.interval+1, dtype=float)
        reg_control_baseline[0] = 1e-6
        self.evo_regular_control(0, self.tau)
        for i in range(self.interval):
            cur_t = (i+1)*self.dt
            cur_state = self.state_regcon[:, i+1]
            reg_control_baseline[i+1] = self.squeeze_fuction_tm(cur_t, cur_state)
        return reg_control_baseline


    def squeeze_fuction(self, current_state):
        """计算当前state下的最佳压缩方向的压缩度(dB)"""
        V_pp_theta = current_state[0] * np.array([np.sin(theta) ** 2 for theta in self.thetaL]) + current_state[1] * np.array(
            [np.cos(theta) ** 2 for theta in self.thetaL]) - 2 * current_state[2] * np.array(
            [np.sin(theta) * np.cos(theta) for theta in self.thetaL])
        best_var = np.min(V_pp_theta)
        best_theta_index = np.argmin(V_pp_theta)
        bestsq_dB = -10 * np.log10((best_var / 0.5))

        return bestsq_dB

    def squeeze_fuction_tm(self, current_time, current_state):
        """计算当前state下的最佳压缩方向的压缩度(dB)的在演化时间上的均值sq/t"""
        V_pp_theta = current_state[0] * np.array([np.sin(theta) ** 2 for theta in self.thetaL]) + current_state[1] * np.array(
            [np.cos(theta) ** 2 for theta in self.thetaL]) - 2 * current_state[2] * np.array(
            [np.sin(theta) * np.cos(theta) for theta in self.thetaL])
        best_var = np.min(V_pp_theta)
        best_theta_index = np.argmin(V_pp_theta)
        bestsq_dB = -10 * np.log10((best_var / 0.5))
        bestsq_dB_timemean = bestsq_dB/(current_time * 1e4)

        return bestsq_dB_timemean


    def reward_fuction(self, sqtm, cur_counter):
        # fine tuning the sq to reward; in principle,

        # # 与连续光情况的压缩度比较计算reward
        # sq_no_control = self.sqtm_nocon_bl[cur_counter]
        # r1 = (sqtm - sq_no_control * 1.001) / sq_no_control * 10  # r<0 can has information too !
        # if self.counter == self.interval - 1:
        #     r1 = r1 * 10

        # 与regular频闪光情况的压缩度比较计算reward
        sq_regular_control = self.sqtm_regcon_bl[cur_counter]
        r2 = (sqtm - sq_regular_control * 1.001) / sq_regular_control * 10
        if self.counter == self.interval -1:
            r2 = r2 * 10

        return r2

    def regular_phi(self, t):
        tT = t / T
        k = int(tT)
        if (tT >= k) and (tT < (k + D / 4)):
            output = 1
        elif (tT >= (k + 1 / 2 - D / 4)) and (tT < (k + 1 / 2 + D / 4)):
            output = 1
        elif (tT >= (k + 1 - D / 4)) and (tT < (k + 1)):
            output = 1
        else:
            output = 0
        return output

    def regular_phiLC(self):
        output = np.zeros(len(self.tL))
        for i in range(len(self.tL)):
            output[i] = self.regular_phi(self.tL[i])
        return output



    def evo_without_control(self, t0, t1):
        """连续光情况下的演化，演化时间：t0->t1; 返回末态"""
        # >>>(加载) init state  at t=t0
        init_idx = round(float(t0 / self.dt))  # >>> restore state from time t0
        V_xx = self.state_nocon[0, init_idx] + 0
        V_pp = self.state_nocon[1, init_idx] + 0
        V_xp = self.state_nocon[2, init_idx] + 0

        end_idx = round(float(t1 / self.dt))
        interval_ = end_idx - init_idx
        full_evolve = np.arange(interval_)


        # >>> control form of continuous_light
        phiL = np.ones_like(self.stro[init_idx:end_idx])

        # 求解传播方程
        for i in full_evolve:
            t = (i+init_idx)  * self.dt  # 演化时刻

            V_xx_ = V_xx + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xx - gamma_inner * (
                    (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) * V_xp) + (
                            (phiL[i] * self.dt) ** 2) * (
                            ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                            V_xx + ((-gamma_inner * (
                            (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) ** 2) * V_pp
                            + 2 * ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                        2 * OmegaL * t)) * (-gamma_inner * (
                            (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)))) * V_xp + (
                                        1 / self.dt) * 0.5 * (kappa ** 2) * (
                                    (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) ** 2 + (
                                    -zeta2 * np.sin(OmegaL * t)) ** 2))

            V_pp_ = V_pp + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_pp + gamma_inner * (
                    (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) * V_xp) + (
                            (phiL[i] * self.dt) ** 2) * (
                            ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                            V_pp + ((+gamma_inner * (
                            (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) ** 2) * V_xx
                            + 2 * ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                        2 * OmegaL * t)) * (+gamma_inner * (
                            (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)))) * V_xp + (
                                        1 / self.dt) * 0.5 * (kappa ** 2) * ((+sigmaSx * np.sin(OmegaL * t)) ** 2 + (
                            -sigmaJx * zeta2 * np.cos(OmegaL * t)) ** 2))

            V_xp_ = V_xp + phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + (
                    sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + gamma_inner * (
                                (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) *
                    V_xx - gamma_inner * ((np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) *
                    V_pp) + ((phiL[i] * self.dt) ** 2) * (((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                2 * OmegaL * t)) * (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t))) * V_xp + (
                                                                      (-gamma_inner * (
                                                                              (np.cos(OmegaL * t)) ** 2 + sigmaSx * (
                                                                                  (np.sin(OmegaL * t)) ** 2))) * (
                                                                                  +gamma_inner * (
                                                                                  (np.sin(
                                                                                      OmegaL * t)) ** 2 + sigmaSx * ((
                                                                                                                         np.cos(
                                                                                                                             OmegaL * t)) ** 2)))) * V_xp + (
                                                                  sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                                                              2 * OmegaL * t)) * (-gamma_inner * (
                    (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) * V_pp + (
                                                                  sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                                                              2 * OmegaL * t)) * (+gamma_inner * (
                    (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) * V_xx + (
                                                                  1 / self.dt) * 0.5 * (kappa ** 2) * (
                                                                  (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) * (
                                                                  +sigmaSx * np.sin(OmegaL * t)) + (
                                                                          -zeta2 * np.sin(OmegaL * t)) * (
                                                                          -sigmaJx * zeta2 * np.cos(
                                                                      OmegaL * t))))

            # 将state转移到next state
            V_xx = V_xx_
            V_pp = V_pp_
            V_xp = V_xp_

            # 储存新的state
            self.store_state_nocon(0, i+init_idx+1, V_xx_)
            self.store_state_nocon(1, i+init_idx+1, V_pp_)
            self.store_state_nocon(2, i+init_idx+1, V_xp_)


        s_end = np.array([V_xx_, V_pp_, V_xp_])
        return s_end

    def evo_regular_control(self, t0, t1):
        """通常情况下的频闪光控制下的演化，演化时间：t0->t1; 返回末态"""
        # >>>(加载) init state  at t=t0
        init_idx = round(float(t0 / self.dt))  # >>> restore state from time t0
        V_xx = self.state_regcon[0, init_idx] + 0
        V_pp = self.state_regcon[1, init_idx] + 0
        V_xp = self.state_regcon[2, init_idx] + 0

        end_idx = round(float(t1 / self.dt))
        interval_ = end_idx - init_idx
        full_evolve = np.arange(interval_)

        # >>> control form of regular_stro_light
        phiL = self.regular_phiLC()[init_idx:end_idx]

        # 求解传播方程
        for i in full_evolve:
            t = (i+init_idx)  * self.dt  # 演化时刻

            V_xx_ = V_xx + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xx - gamma_inner * (
                    (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) * V_xp) + (
                            (phiL[i] * self.dt) ** 2) * (
                            ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                            V_xx + ((-gamma_inner * (
                            (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) ** 2) * V_pp
                            + 2 * ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                        2 * OmegaL * t)) * (-gamma_inner * (
                            (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)))) * V_xp + (
                                        1 / self.dt) * 0.5 * (kappa ** 2) * (
                                    (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) ** 2 + (
                                    -zeta2 * np.sin(OmegaL * t)) ** 2))

            V_pp_ = V_pp + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_pp + gamma_inner * (
                    (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) * V_xp) + (
                            (phiL[i] * self.dt) ** 2) * (
                            ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                            V_pp + ((+gamma_inner * (
                            (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) ** 2) * V_xx
                            + 2 * ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                        2 * OmegaL * t)) * (+gamma_inner * (
                            (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)))) * V_xp + (
                                        1 / self.dt) * 0.5 * (kappa ** 2) * ((+sigmaSx * np.sin(OmegaL * t)) ** 2 + (
                            -sigmaJx * zeta2 * np.cos(OmegaL * t)) ** 2))

            V_xp_ = V_xp + phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + (
                    sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + gamma_inner * (
                                (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) *
                    V_xx - gamma_inner * ((np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) *
                    V_pp) + ((phiL[i] * self.dt) ** 2) * (((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                2 * OmegaL * t)) * (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t))) * V_xp + (
                                                                      (-gamma_inner * (
                                                                              (np.cos(OmegaL * t)) ** 2 + sigmaSx * (
                                                                                  (np.sin(OmegaL * t)) ** 2))) * (
                                                                                  +gamma_inner * (
                                                                                  (np.sin(
                                                                                      OmegaL * t)) ** 2 + sigmaSx * ((
                                                                                                                         np.cos(
                                                                                                                             OmegaL * t)) ** 2)))) * V_xp + (
                                                                  sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                                                              2 * OmegaL * t)) * (-gamma_inner * (
                    (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) * V_pp + (
                                                                  sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                                                              2 * OmegaL * t)) * (+gamma_inner * (
                    (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) * V_xx + (
                                                                  1 / self.dt) * 0.5 * (kappa ** 2) * (
                                                                  (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) * (
                                                                  +sigmaSx * np.sin(OmegaL * t)) + (
                                                                          -zeta2 * np.sin(OmegaL * t)) * (
                                                                          -sigmaJx * zeta2 * np.cos(
                                                                      OmegaL * t))))


            # 将state转移到next state
            V_xx = V_xx_
            V_pp = V_pp_
            V_xp = V_xp_

            # 储存新的state
            self.store_state_regcon(0, i+init_idx+1, V_xx_)
            self.store_state_regcon(1, i+init_idx+1, V_pp_)
            self.store_state_regcon(2, i+init_idx+1, V_xp_)


        s_end = np.array([V_xx_, V_pp_, V_xp_])
        return s_end

    def evo_with_control(self, t0, t1):
        """频闪光控制情况下的演化，演化时间：t0->t1; 返回末态"""
        # >>>(加载) init state  at t=t0
        init_idx = round(float(t0 / self.dt))  # >>> restore state from time t0
        V_xx = self.state[0, init_idx] + 0
        V_pp = self.state[1, init_idx] + 0
        V_xp = self.state[2, init_idx] + 0

        end_idx = round(float(t1 / self.dt))
        interval_ = end_idx - init_idx
        full_evolve = np.arange(interval_)

        # >>> control form of stro_light
        phiL = self.stro[init_idx:end_idx]

        # 求解传播方程
        for i in full_evolve:
            t = (i+init_idx) * self.dt  # 演化时刻

            V_xx_ = V_xx + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xx - gamma_inner * (
                    (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) * V_xp) + (
                                  (phiL[i] * self.dt) ** 2) * (
                                  ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                                  V_xx + ((-gamma_inner * (
                                  (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) ** 2) * V_pp
                                       + 2 * ((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                              2 * OmegaL * t)) * (-gamma_inner * (
                                  (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)))) * V_xp + (1 / self.dt) * 0.5 * (kappa ** 2) * (
                                              (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) ** 2 + (
                                              -zeta2 * np.sin(OmegaL * t)) ** 2))

            V_pp_ = V_pp + 2 * phiL[i] * self.dt * (
                    (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_pp+ gamma_inner * (
                    (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) * V_xp) + (
                                  (phiL[i] * self.dt) ** 2) * (
                                  ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) ** 2) *
                                  V_pp + ((+gamma_inner * (
                                  (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) ** 2) * V_xx
                                      + 2 * ((sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                              2 * OmegaL * t)) * (+gamma_inner * (
                                  (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)))) * V_xp + (1 / self.dt) * 0.5 * (kappa ** 2) * ((+sigmaSx * np.sin(OmegaL * t)) ** 2 + (
                                  -sigmaJx * zeta2 * np.cos(OmegaL * t)) ** 2))

            V_xp_ = V_xp + phiL[i] * self.dt * (
                        (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + (
                            sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(2 * OmegaL * t)) * V_xp + gamma_inner * ((np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)) *
                        V_xx- gamma_inner * ((np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2)) *
                        V_pp) + ((phiL[i] * self.dt) ** 2) * (((sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                2 * OmegaL * t)) * (sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(2 * OmegaL * t))) * V_xp + ((-gamma_inner * (
                        (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) * (+gamma_inner * (
                        (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2)))) * V_xp + (
                                                                        sigmaSx * gamma_sw + sigmaInner * gamma_inner * np.sin(
                                                                    2 * OmegaL * t)) * (-gamma_inner * (
                        (np.cos(OmegaL * t)) ** 2 + sigmaSx * ((np.sin(OmegaL * t)) ** 2))) * V_pp + (
                                                                        sigmaSx * gamma_sw - sigmaInner * gamma_inner * np.sin(
                                                                    2 * OmegaL * t)) * (+gamma_inner * (
                        (np.sin(OmegaL * t)) ** 2 + sigmaSx * ((np.cos(OmegaL * t)) ** 2))) * V_xx + (
                                                                        1 / self.dt) * 0.5 * (kappa ** 2) * (
                                                                        (-sigmaSx * sigmaJx * np.cos(OmegaL * t)) * (
                                                                            +sigmaSx * np.sin(OmegaL * t)) + (
                                                                                    -zeta2 * np.sin(OmegaL * t)) * (
                                                                                    -sigmaJx * zeta2 * np.cos(
                                                                                OmegaL * t))))



            # 将state转移到next state
            V_xx = V_xx_
            V_pp = V_pp_
            V_xp = V_xp_


            # 储存新的state
            self.store_state(0, i+init_idx+1, V_xx_)
            self.store_state(1, i+init_idx+1, V_pp_)
            self.store_state(2, i+init_idx+1, V_xp_)

        s_end = np.array([V_xx_, V_pp_, V_xp_])
        return s_end

    def _translateN_V(self, _action):
        # we restrict _action field to [-maxvk, maxvk]
        _action = np.clip(_action, 0, self.maxvk) #.astype(np.float32)
        # maybe need to translate action to Vk
        #_action *= 0.5
        return _action

    def ResPulse(self, _action):
        """用action调控频闪相对于regular频闪的的residual：在regular频闪基础上稍微改动输出为1时的频闪光强，保持相同占空比，regular输出为0的时刻则让被优化的频闪也为0"""
        # we restrict _action field to [-maxvk, maxvk]
        counter = self.counter
        if self.reg_stro[counter] == 1:
            _action = np.clip(_action, 1-self.resvkmin, 1+self.resvkmax) #.astype(np.float32)
        else:
            _action = np.array([0.0])

        # maybe need to translate action to Vk
        #_action *= 0.5
        return _action

    def ResPulse_with_dutychange(self, _action):
        """用action调控频闪相对于regular频闪的的residual：既微调光强，也微调占空比"""
        # we restrict _action field to [-maxvk, maxvk]
        counter = self.counter
        if self.reg_stro[counter] == 1:
            _action = np.clip(_action, 1-self.resvkmin, 1+self.resvkmax) #.astype(np.float32)

        elif ((counter > 0) | (counter < self.interval-1)) & (self.reg_stro[counter]==0) & ((self.reg_stro[counter-1]==1) | (self.reg_stro[counter+1]==1)):
            _action = np.clip(_action, 1 - self.resvkmin, 1 + self.resvkmax)  # .astype(np.float32)

        else:
            _action = np.array([0.0])

        # maybe need to translate action to Vk
        #_action *= 0.5
        return _action

    def step(self, action):
        done = False

        # self.counter < self.interval:  # <<< in the playground(evolution time)
        # new_action = self._translateN_V(action)
        new_action = self.ResPulse(action)
        self.stro[self.counter] = new_action

        # calculate evolve to current time
        pre_time = self.counter * self.dt
        cur_time = (self.counter + 1) * self.dt

        cur_state = self.evo_with_control(pre_time, cur_time)

        # 计算当前<时间平均压缩度>
        cur_sqtm = self.squeeze_fuction_tm(cur_time, cur_state)

        # reward from sqtm at cur_time
        reward = 0
        reward += self.reward_fuction(cur_sqtm, self.counter+1)

        # reach the last time interval
        if self.counter == self.interval-1:
            done = True
        # tell agent to tune control field in the next time slice
        self.counter += 1

        return cur_state, reward, done, cur_sqtm
















