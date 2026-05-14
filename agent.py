import numpy as np
from typing import Tuple, List

class QLearningAgent:
    def __init__(self, 
                 state_space: Tuple[int, int],
                 action_space: int = 4,
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.95,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995):
        
        self.state_space = state_space
        self.action_space = action_space
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Инициализация Q-таблицы
        self.q_table = np.zeros((state_space[0], state_space[1], action_space))
        
    def choose_action(self, state: Tuple[int, int], training: bool = True) -> int:
        """Выбор действия с использованием epsilon-greedy"""
        y, x = state
        
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_space)
        else:
            return np.argmax(self.q_table[y, x])
    
    def update_q_value(self, 
                       state: Tuple[int, int], 
                       action: int, 
                       reward: float, 
                       next_state: Tuple[int, int],
                       done: bool):
        """Обновление Q-значения по формуле Q-Learning"""
        y, x = state
        next_y, next_x = next_state
        
        current_q = self.q_table[y, x, action]
        
        if done:
            target = reward
        else:
            max_next_q = np.max(self.q_table[next_y, next_x])
            target = reward + self.discount_factor * max_next_q
        
        self.q_table[y, x, action] = current_q + self.learning_rate * (target - current_q)
    
    def update_epsilon(self):
        """Уменьшение epsilon"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_q_table(self, filename: str = 'q_table.npy'):
        """Сохранение Q-таблицы"""
        np.save(filename, self.q_table)
        print(f"Q-table сохранена в {filename}")
    
    def load_q_table(self, filename: str = 'q_table.npy'):
        """Загрузка Q-таблицы"""
        try:
            self.q_table = np.load(filename)
            print(f"Q-table загружена из {filename}")
            return True
        except FileNotFoundError:
            print(f"Файл {filename} не найден. Начинаем обучение с нуля.")
            return False
    
    def get_best_path(self, start: Tuple[int, int], goal: Tuple[int, int], env) -> List[Tuple[int, int]]:
        """Получение лучшего пути из Q-таблицы"""
        path = [start]
        current = start
        visited = set([start])
        
        for _ in range(100):
            if current == goal:
                break
            
            y, x = current
            action = np.argmax(self.q_table[y, x])
            dy, dx = env.actions[action]
            next_pos = (current[0] + dy, current[1] + dx)
            
            if (0 <= next_pos[0] < env.size and 
                0 <= next_pos[1] < env.size and 
                env.maze[next_pos[0], next_pos[1]] != 1):
                
                if next_pos in visited:
                    break
                
                path.append(next_pos)
                visited.add(next_pos)
                current = next_pos
            else:
                break
        
        return path