from __future__ import annotations
import abc
from collections import deque
from math import exp
import wandb  # Added wandb import
import numpy as np  # Import numpy for solving the polynomial
import numpy.linalg as linalg  # Added for handling linear algebra exceptions

class ADRCLagrangian(abc.ABC):
    """ADRC version of Lagrangian.

    This module implements the ADRC version of the Lagrangian method.

    Args:
        adrc_kp (float): The proportional gain of the ADRC controller.
        adrc_kd (float): The derivative gain of the ADRC controller.
        adrc_d_delay (int): The delay of the derivative term.
        alpha (float): The alpha in [0.5,1], hyper-parameter in fal non-linear function.
        delta (float): The delta is a small number, hyper-parameter in fal non-linear function.
        TD_cycle (float): The time cycle in tracking differentiator.
        adrc_delta_p_ema_alpha (float): The exponential moving average alpha of delta_p.
        adrc_delta_d_ema_alpha (float): The exponential moving average alpha of delta_d.
        sum_norm (bool): Whether to use the sum norm.
        diff_norm (bool): Whether to use the diff norm.
        penalty_max (int): The maximum penalty.
        lagrangian_multiplier_init (float): The initial value of the lagrangian multiplier.
        cost_limit (float): The cost limit.
    """

    def __init__(
        self,
        adrc_kp: float,
        adrc_kd: float,
        adrc_d_delay: int,
        alpha: float,
        delta: float,
        TD_cycle: float,
        adrc_delta_p_ema_alpha: float,
        adrc_delta_d_ema_alpha: float,
        sum_norm: bool,
        diff_norm: bool,
        penalty_max: int,
        lagrangian_multiplier_init: float,
        cost_limit: float,
        c_r: float
    ) -> None:
        """Initialize an instance of ADRCLagrangian."""
        self._adrc_kp: float = adrc_kp
        self._adrc_kd: float = adrc_kd
        self._TD_cycle: float = TD_cycle
        self._adrc_d_delay = adrc_d_delay
        self._adrc_delta_p_ema_alpha: float = adrc_delta_p_ema_alpha
        self._adrc_delta_d_ema_alpha: float = adrc_delta_d_ema_alpha
        self._penalty_max: int = penalty_max
        self._sum_norm: bool = sum_norm
        self._diff_norm: bool = diff_norm
        self._adrc_i: float = lagrangian_multiplier_init
        self._cost_ds: deque[float] = deque(maxlen=self._adrc_d_delay)
        self._cost_ds.append(0.0)
        self._delta_p: float = 0.0
        self._cost_d: float = 0.0
        self._cost_limit: float = cost_limit
        self._cost_penalty: float = 0.0
        self._time_counter: int = 0
        self._initial_cost: float = 0.0
        self.max_L1 : float=0.0  # Initialize max L1 as negative infinity
        self.max_L2 : float=0.0  # Initialize max L2 as negative infinity
        self._adrc_o: float = 0.0  # Initialize _adrc_o to avoid AttributeError
        self._prev_adrc_o: float = 0.0  # Initialize _prev_adrc_o to avoid AttributeError
        self.c_r: float=c_r  # Initialize c_r for curve function
    @property
    def lagrangian_multiplier(self) -> float:
        """The lagrangian multiplier."""
        return self._cost_penalty


    def curve(self, t):
        """Generate a smooth curve from the initial cost to the cost limit using the new formula."""
        initial_cost = self._initial_cost  # The starting cost
        y_c = self._cost_limit  # The target cost, fixed at self._cost_limit
        c_r = self.c_r  # You can adjust this decay rate as needed, or make it configurable
        return y_c + (initial_cost - y_c) * exp(-c_r * t) + c_r * (initial_cost - y_c) * t * exp(-c_r * t)

    def tracking_differentiator(self, ep_cost_avg, time_counter):
        """Tracking differentiator. Introduce a smooth curve from current cost to cost_limit."""
        initial_cost = self._initial_cost
        now_cost = ep_cost_avg
        cost_limit = self._cost_limit

        # 使用 time_counter 代替原来的内部循环
        t = time_counter

        # 直接根据当前 time_counter 计算 next_value
        next_value = self.curve(t)

        # 如果当前曲线值超过当前成本，跳过
        if next_value > now_cost:
            # 如果曲线值超过成本，直接返回初始导数
            first_derivative = 0
            second_derivative = 0
        else:
            # Calculate first and second derivative based on the modified curve formula
            c_r = self.c_r  # Using the same decay rate as in the curve function
            first_derivative = -(initial_cost - cost_limit) * c_r * exp(-c_r * t) + c_r * (initial_cost - cost_limit) * exp(-c_r * t)
            second_derivative = -c_r ** 2 * (initial_cost - cost_limit) * exp(-c_r * t) + c_r ** 2 * (initial_cost - cost_limit) * t * exp(-c_r * t)

        return first_derivative, second_derivative, next_value

    def calculate_w(self) -> tuple:
        """Calculate or return the value of w based on cost and adrc_o derivatives."""
        # Initialize default return values
        w_max = 0.0
        term1 = 0.0
        term2 = 0.0
        term3 = 0.0
        adrc_o_first_derivative = 0.0
        cost_first_derivative = 0.0
        cost_second_derivative = 0.0
        cost_third_derivative = 0.0
        L1 = 0.0
        L2 = 0.0
        n0 = 0.0
        n1 = 0.0
        n2 = 0.0
        n3 = 0.0
        n4 = 0.0

        # Step 1: Calculate the first derivative of cost (using discrete difference)
        if len(self._cost_ds) >= 2:
            # Use the average change over the whole deque for first derivative
            cost_first_derivative = (self._cost_ds[-1] - self._cost_ds[0]) / len(self._cost_ds)
        else:
            # Not enough history, set cost_first_derivative to 0
            return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative, cost_third_derivative,L1, L2, n0, n1, n2, n3, n4

        # Step 2: Calculate the second derivative of cost using a similar smoothing method
        if len(self._cost_ds) >= 3:
            # Average change rate difference across the deque for second derivative
            cost_second_derivative = (self._cost_ds[-1] - 2 * self._cost_ds[len(self._cost_ds) // 2] + self._cost_ds[0]) / len(self._cost_ds)
        else:
            # Not enough history, set cost_second_derivative to 0 and return
            return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative, cost_third_derivative, L1, L2, n0, n1, n2, n3, n4

        # Step 3: Calculate the third derivative of cost using discrete difference
        if len(self._cost_ds) >= 4:
            # Use the values from the deque to estimate the third derivative
            cost_third_derivative = (
                self._cost_ds[-1] - 3 * self._cost_ds[-2] + 3 * self._cost_ds[len(self._cost_ds) // 2] - self._cost_ds[0]
            ) / (len(self._cost_ds) ** 3)  # Adjust for scale
        else:
            # Not enough history, set cost_third_derivative to 0 and return
            return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative, cost_third_derivative, L1, L2, n0, n1, n2, n3, n4

        # Step 4: Calculate the first derivative of adrc_o (using discrete difference)
        if hasattr(self, '_prev_adrc_o'):  # Check if the previous adrc_o exists
            # Calculate the difference with previous adrc_o
            adrc_o_first_derivative = self._adrc_o - self._prev_adrc_o
        else:
            # Initialize _prev_adrc_o on the first run, set adrc_o_first_derivative to 0
            adrc_o_first_derivative = 0.0

        # Store the current adrc_o for future use
        self._prev_adrc_o = self._adrc_o

        # Step 5: Calculate L1 and L2 based on the provided formulas
        if cost_first_derivative != 0:  # Avoid division by zero
            L1=abs(cost_third_derivative)/abs(cost_first_derivative)
            #L1=abs((cost_third_derivative/cost_first_derivative) - (adrc_o_first_derivative/cost_first_derivative))
        if cost_second_derivative != 0:  # Avoid division by zero
            L2=abs(cost_third_derivative)/abs(cost_second_derivative)
            #L2=abs((cost_third_derivative/cost_second_derivative) - (adrc_o_first_derivative/cost_second_derivative))
        # Update max L1 and L2
        #self.max_L1 = 1
        #self.max_L2 = 1
        self.max_L1 = max(self.max_L1, L1)
        self.max_L2 = max(self.max_L2, L2)
        # Step 5: Calculate n0, n1, n2, n3, n4 based on the formulas
        k_ap = self._adrc_kp  # Proportional gain
        k_ad = self._adrc_kd  # Derivative gain

        # Calculate n0
        n0 = k_ad ** 2

        # Calculate n1
        n1 = 2 * k_ad * (k_ad * (k_ad - self.max_L2) - self.max_L1)

        # Calculate n2
        term1_n2 = 2 * k_ad * (k_ap - self.max_L1) * (k_ad - self.max_L2)
        term2_n2 = (k_ad * (k_ad - self.max_L2) - self.max_L1) ** 2
        term3_n2 = self.max_L2 ** 2 * k_ap
        n2 = term1_n2 + term2_n2 - term3_n2

        # Calculate n3
        term1_n3 = 2 * (k_ad * (k_ad - self.max_L2) - self.max_L1) * (k_ap - self.max_L1) * (k_ad - self.max_L2)
        term2_n3 = self.max_L2 ** 2 * k_ap * (k_ad - self.max_L2)
        n3 = term1_n3 - term2_n3

        # Calculate n4
        n4 = (k_ap - self.max_L1) ** 2 * (k_ad - self.max_L2) ** 2

        # Step 6: Solve the polynomial equation n0*w^4 + n1*w^3 + n2*w^2 + n3*w + n4 = 0
        # Using numpy.roots() to solve the equation, while checking for any invalid values in coefficients
        coefficients = [n0, n1, n2, n3, n4]  # Coefficients of the polynomial
        if any(np.isinf(coeff) or np.isnan(coeff) for coeff in coefficients):
            # Invalid coefficients, skip further calculations
            return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative,cost_third_derivative, L1, L2, n0, n1, n2, n3, n4

        try:
            roots = np.roots(coefficients)  # Get all roots of the equation
        except linalg.LinAlgError:
            # Handle any potential linear algebra errors
            return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative, cost_third_derivative,L1, L2, n0, n1, n2, n3, n4

        # Step 7: Choose the real, non-negative root for w
        w_candidates = [r.real for r in roots if np.isreal(r) and r.real >= 0]  # Filter real, non-negative roots

        # Step 8: Calculate \(\bar{\omega}_o\)
        bar_omega_o = max(w_candidates) if w_candidates else 0

        # Step 9: Calculate \(\omega_o^*\)
        term1 = max(0, (self.max_L1 - k_ap) / k_ad)
        term2 = self.max_L2 - k_ad
        term3 = bar_omega_o

        w_max = max(0, term1, term2, term3)

        # Return the calculated value of w_max and other variables
        return w_max, term1, term2, term3, len(self._cost_ds), adrc_o_first_derivative, cost_first_derivative, cost_second_derivative, cost_third_derivative,L1, L2, n0, n1, n2, n3, n4

        



    def adrc_update(self, reward: float, ep_cost_avg: float) -> None:
        """Update the ADRC controller and log parameter changes to wandb."""
        if self._time_counter == 0:
            self._initial_cost = ep_cost_avg
        """
        if self._initial_cost < ep_cost_avg:
            self._initial_cost = ep_cost_avg
        """
        
        self._time_counter += 1
        sigma = 10
        ep_cost_avg = ep_cost_avg + np.random.normal(0, sigma)
        # Calculate the next value from tracking differentiator
        first_derivative, second_derivative, next_value = self.tracking_differentiator(ep_cost_avg, self._time_counter)
        delta = float(ep_cost_avg - next_value)
        #delta=max(0, ep_cost_avg - next_value)
        # Use static kp, ki, kd parameters
        k_ap = self._adrc_kp
        k_ad = self._adrc_kd

        # 当前时间步的w需要函数计算

        w, term1,term2,term3,len_of_cost_ds,adrc_o_first_derivative,cost_first_derivative,cost_second_derivative,cost_third_derivative,L1,L2 ,n0,n1,n2,n3,n4 = self.calculate_w()
        
        kp = k_ap + w * k_ad
        kd = k_ad + w
        ki = w * k_ap
        
        # ablation study
        # kp = 0.1
        # kd = 0.01
        # ki = 0.01

        # Calculate error components
        e0 = self._adrc_i  # Integral error
        e1 = self._delta_p  # Proportional error


        e2 = max(0.0, (self._cost_d - self._cost_ds[0]) / len(self._cost_ds) - first_derivative)  # Derivative error (difference with first stored value)


        # Update the integral term
        self._adrc_i = max(0.0, self._adrc_i + delta)

        # Directly update proportional error and current cost
        self._delta_p = delta
        self._cost_d = float(ep_cost_avg)



        # Calculate control output using linear PID control law (e2 is calculated as the difference)
        adrc_o = (
            ki * e0 +  # Integral term
            kp * e1 +  # Proportional term
            kd * e2 -   # Derivative term (difference)
            second_derivative
        )
        self._adrc_o = adrc_o
        # Update cost penalty
        self._cost_penalty = max(0.0, adrc_o)
        
        if self._diff_norm:
            self._cost_penalty = min(1.0, self._cost_penalty)
        if not (self._diff_norm or self._sum_norm):
            self._cost_penalty = min(self._cost_penalty, self._penalty_max)

        # Append current cost to deque for next time step
        self._cost_ds.append(self._cost_d)

        # Log parameter changes to wandb
        """
        wandb.log({
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "cost_penalty": self._cost_penalty,
            "episode_cost_avg": ep_cost_avg,
            "delta": delta,
            "e0": e0,
            "e1": e1,
            "e2": e2,
            "kp_adrc": kp * e1,
            "ki_adrc": ki * e0,
            "kd_adrc": kd * e2,
            "kc_adrc": second_derivative,
            "w":w,
            "term1":term1,
            "term2":term2,
            "term3":term3,
            "len_of_cost_ds":len_of_cost_ds,
            "adrc_o_first_derivative":adrc_o_first_derivative,
            "self._adrc_o":self._adrc_o,
            "self._prev_adrc_o":self._prev_adrc_o,
            "cost_first_derivative":cost_first_derivative,
            "cost_second_derivative":cost_second_derivative,
            "cost_third_derivative":cost_third_derivative,
            "L1":L1,
            "L2":L2,
            "max_L1":self.max_L1,
            "max_L2":self.max_L2,
            "n0":n0,
            "n1":n1,
            "n2":n2,
            "n3":n3,
            "n4":n4
        })
        """