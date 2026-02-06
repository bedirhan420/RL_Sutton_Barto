import numpy as np
import matplotlib.pyplot as plt

class SlotMachineEnv:
    def __init__(self,n_arms=5,stationary=True):
        self.n_arms = n_arms
        self.stationary = stationary
        
        # Her kolun vereceği ortalama ödül
        self.true_means = np.random.randn(n_arms)
        
    def step(self,action):
        """ 
            Seçilen kolu (action) çeker ve bir ödül döndürür
            Ödül = Gerçek Ortalama + Gürültü
        """
        
        reward = np.random.normal(loc=self.true_means[action],scale=1.0)
        
        # Ortam durağan değilse , her adımda makine ayarları kayar (Random Walk)
        if not self.stationary:
            self.true_means += np.random.normal(0,0.01,self.n_arms)
        
        return reward
    
class BanditAgent:
    def __init__(self,n_arms,epsilon=0.1,alpha=None):
        """   
        A simple bandit algorithm (Sutton & Barto, Section 2.4)
         
        Initialize, for a = 1 to k:
            Q(a) <- 0
            N(a) <- 0
        
        Loop for ever:
            A <- epsilon-greedy(Q)
                With probability epsilon: A <- random action
                Else: A <- argmax_a Q(a)
            R <- bandit(A)
            N(A) <- N(A) + 1
            Q(A) <- Q(A) + (1/N(A)) * (R - Q(A))
        
        Note: For non-stationary problems, the step size (1/N(A)) 
        is replaced by a constant alpha (0 < alpha <= 1).
      
        Args:
            n_arms (_type_): Kol sayısı
            epsilon (float, optional): Ortalama alır. Defaults to 0.1.
            alpha (_type_, optional): sabit adım. Defaults to None.
        """
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.alpha = alpha
        
        # Q Tablosu: Her kolun tahmini değeri
        self.Q = np.zeros(n_arms)
        # N Tablosu: Her kolun kaç kere çekildiği
        self.N = np.zeros(n_arms)
    
    def select_action(self):
        # epsilon - greedy
        if np.random.rand()<self.epsilon:
            return np.random.randint(self.n_arms)
        
        best_q = np.max(self.Q)
        candidates = np.where(self.Q == best_q)[0]
        return np.random.choice(candidates)
    
    def update(self,action,reward):
        self.N[action] +=  1
        
        if self.alpha is None:
            # Ortalama Formülü: Q_yeni = Q_eski + (1/N) * (Reward - Q_eski)
            # Geçmişi asla unutmaz.
            step_size = 1.0 / self.N[action]
            self.Q[action] += step_size*(reward - self.Q[action])  
        else:
            # Sabit Adım (Alpha) Formülü: Q_yeni = Q_eski + alpha * (Reward - Q_eski)
            # Eski bilgileri yavaşça unutur, yeniye odaklanır.
            self.Q[action] += self.alpha * (reward - self.Q[action])
    
def run_experiment(env,agent,steps=1000):
    rewards = []
    best_action_counts = []
    
    for s in range(steps):
        action = agent.select_action()
        reward = env.step(action)
        agent.update(action,reward)
        rewards.append(reward)
        
        optimal_action = np.argmax(env.true_means)
        best_action_counts.append(1 if action == optimal_action else 0)
        
    return rewards,best_action_counts

if __name__ == "__main__":
    np.random.seed(42)
    
    print("--- SENARYO 1: DURAĞAN (STATIONARY) ---")
    steps = 2000
    env_stat = SlotMachineEnv(n_arms=10, stationary=True)
    agent_sample_avg = BanditAgent(n_arms=10, epsilon=0.1, alpha=None)
    rew_stat, _ = run_experiment(env_stat, agent_sample_avg, steps)
    
    print("--- SENARYO 2: DEĞİŞKEN (NON-STATIONARY) ---")
    env_nonstat = SlotMachineEnv(n_arms=10, stationary=False)
    agent_classic = BanditAgent(n_arms=10, epsilon=0.1, alpha=None)
    agent_alpha = BanditAgent(n_arms=10, epsilon=0.1, alpha=0.1)
    rew_ns_classic, _ = run_experiment(env_nonstat, agent_classic, steps)
    env_nonstat = SlotMachineEnv(n_arms=10, stationary=False) 
    env_nonstat.true_means = np.random.randn(10) # Başlangıcı rastgele
    rew_ns_alpha, _ = run_experiment(env_nonstat, agent_alpha, steps)
    
    # Grafik 1: Kümülatif Ödül (Stationary)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(np.cumsum(rew_stat), label='Sample Average Ajanı')
    plt.title('Durağan Ortamda Toplam Kazanç')
    plt.xlabel('Adım Sayısı (Pull)')
    plt.ylabel('Toplam Ödül')
    plt.legend()
    plt.grid(True)
    
    # Grafik 2: Hareketli Ortalama Ödül (Non-Stationary Karşılaştırma)
    def moving_average(a, n=50):
        ret = np.cumsum(a, dtype=float)
        ret[n:] = ret[n:] - ret[:-n]
        return ret[n - 1:] / n

    plt.subplot(1, 2, 2)
    plt.plot(moving_average(rew_ns_classic), label='Klasik Ajan (alpha=None)', alpha=0.7)
    plt.plot(moving_average(rew_ns_alpha), label='Adapte Olan Ajan (alpha=0.1)', color='orange')
    plt.title('Değişken Ortamda Anlık Performans')
    plt.xlabel('Adım Sayısı')
    plt.ylabel('Ortalama Ödül (Son 50 adım)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("1_BANDIT/bandit_performans_analizi.png", dpi=300, bbox_inches='tight')
    print("Grafik 'bandit_performans_analizi.png' olarak kaydedildi.")
    
    plt.show()
    
    print("Grafik 1: Ajanın ödülü sürekli artıyor, yani en iyi makineyi buldu.")
    print("Grafik 2: Değişken ortamda Turuncu çizgi (Alpha) genelde daha yüksek kalır,")
    print("          çünkü Mavi çizgi (Klasik) eski bilgileri unutamadığı için yeni şanslara adapte olamaz.")