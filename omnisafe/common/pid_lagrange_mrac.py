from collections import deque
import abc
import wandb

class PIDLagrangian_MRAC(abc.ABC):
    """PID version of Lagrangian with MRAC-based adaptive update.

    This class extends the original PIDLagrangian by incorporating Model Reference Adaptive Control (MRAC) principles
    to dynamically adjust PID controller parameters (K_p, K_i, K_d) using the MIT rule and finite difference methods
    to approximate gradients with respect to PID parameters.

    Args:
        pid_kp (float): The proportional gain of the PID controller.
        pid_ki (float): The integral gain of the PID controller.
        pid_kd (float): The derivative gain of the PID controller.
        pid_d_delay (int): The delay of the derivative term.
        pid_delta_p_ema_alpha (float): The exponential moving average alpha of the delta_p.
        pid_delta_d_ema_alpha (float): The exponential moving average alpha of the delta_d.
        sum_norm (bool): Whether to use the sum norm.
        diff_norm (bool): Whether to use the diff norm.
        penalty_max (int): The maximum penalty.
        lagrangian_multiplier_init (float): The initial value of the lagrangian multiplier.
        cost_limit (float): The cost limit.

    Methods:
        pid_update: Updates the PID parameters using MRAC-based adaptation.
        compute_sensitivity: Computes numerical gradient (sensitivity) with respect to a given PID parameter.
    """

    def __init__(
        self,
        pid_kp: float,
        pid_ki: float,
        pid_kd: float,
        pid_d_delay: int,
        pid_delta_p_ema_alpha: float,
        pid_delta_d_ema_alpha: float,
        sum_norm: bool,
        diff_norm: bool,
        penalty_max: int,
        lagrangian_multiplier_init: float,
        cost_limit: float,
    ) -> None:
        """Initialize an instance of PIDLagrangian_MRAC."""
        self._pid_kp: float = pid_kp
        self._pid_ki: float = pid_ki
        self._pid_kd: float = pid_kd
        self._pid_d_delay = pid_d_delay
        self._pid_delta_p_ema_alpha: float = pid_delta_p_ema_alpha
        self._pid_delta_d_ema_alpha: float = pid_delta_d_ema_alpha
        self._penalty_max: int = penalty_max
        self._sum_norm: bool = sum_norm
        self._diff_norm: bool = diff_norm
        self._pid_i: float = lagrangian_multiplier_init
        self._cost_ds: deque[float] = deque(maxlen=self._pid_d_delay)
        self._cost_ds.append(0.0)
        self._delta_p: float = 0.0
        self._cost_d: float = 0.0
        self._cost_limit: float = cost_limit
        self._cost_penalty: float = 0.0

    @property
    def lagrangian_multiplier(self) -> float:
        """The lagrangian multiplier."""
        return self._cost_penalty

    def compute_sensitivity(self, param_name: str, epsilon: float = 1e-4):
        """Compute the numerical gradient (sensitivity) of the cost function with respect to a PID parameter.
        
        Args:
            param_name (str): Name of the parameter to compute the gradient for ('pid_kp', 'pid_ki', 'pid_kd').
            epsilon (float): Small value for finite difference computation.

        Returns:
            float: Numerical gradient (sensitivity) with respect to the parameter.
        """
        # Backup original parameter value
        original_value = getattr(self, param_name)

        # Perturb the parameter positively
        setattr(self, param_name, original_value + epsilon)
        cost_plus = self.evaluate_cost()  # Evaluate the cost (y_p) with perturbed parameter

        # Perturb the parameter negatively
        setattr(self, param_name, original_value - epsilon)
        cost_minus = self.evaluate_cost()  # Evaluate the cost (y_p) with perturbed parameter

        # Restore original parameter value
        setattr(self, param_name, original_value)

        # Compute the sensitivity (numerical gradient)
        sensitivity = (cost_plus - cost_minus) / (2 * epsilon)

        return sensitivity

    def evaluate_cost(self):
        """This method should evaluate and return the current cost or performance metric from the environment.
        This function should be customized based on how you interact with your environment.
        """
        raise NotImplementedError("This method should be implemented to interact with the environment.")

    def pid_update(self, ep_cost_avg: float, gamma_p: float, gamma_i: float, gamma_d: float) -> None:
        """Update the PID controller using MRAC-based adaptation (MIT rule).

        Args:
            ep_cost_avg (float): The average cost of the current episode.
            gamma_p (float): Learning rate for K_p adaptation.
            gamma_i (float): Learning rate for K_i adaptation.
            gamma_d (float): Learning rate for K_d adaptation.
        """
        # Calculate the error between current cost and cost limit
        error = ep_cost_avg - self._cost_limit

        # Calculate sensitivities (numerical gradients)
        sensitivity_Kp = self.compute_sensitivity('pid_kp')
        sensitivity_Ki = self.compute_sensitivity('pid_ki')
        sensitivity_Kd = self.compute_sensitivity('pid_kd')

        # Update PID parameters based on MIT rule
        self._pid_kp += -gamma_p * error * sensitivity_Kp
        self._pid_ki += -gamma_i * error * sensitivity_Ki
        self._pid_kd += -gamma_d * error * sensitivity_Kd

        # Ensure PID parameters are non-negative
        self._pid_kp = max(0.0, self._pid_kp)
        self._pid_ki = max(0.0, self._pid_ki)
        self._pid_kd = max(0.0, self._pid_kd)

        # Calculate PID control law
        delta = float(ep_cost_avg - self._cost_limit)
        self._pid_i = max(0.0, self._pid_i + delta * self._pid_ki)

        if self._diff_norm:
            self._pid_i = max(0.0, min(1.0, self._pid_i))

        a_p = self._pid_delta_p_ema_alpha
        self._delta_p *= a_p
        self._delta_p += (1 - a_p) * delta

        a_d = self._pid_delta_d_ema_alpha
        self._cost_d *= a_d
        self._cost_d += (1 - a_d) * float(ep_cost_avg)

        pid_d = max(0.0, self._cost_d - self._cost_ds[0])
        pid_o = self._pid_kp * self._delta_p + self._pid_i + self._pid_kd * pid_d
        self._cost_penalty = max(0.0, pid_o)

        if self._diff_norm:
            self._cost_penalty = min(1.0, self._cost_penalty)
        if not (self._diff_norm or self._sum_norm):
            self._cost_penalty = min(self._cost_penalty, self._penalty_max)

        self._cost_ds.append(self._cost_d)

        # Optional logging or tracking of the updated parameters and errors
        self.log_metrics(ep_cost_avg, delta, pid_o, pid_d)

    def log_metrics(self, ep_cost_avg, delta, pid_o, pid_d):
        """Logs the relevant metrics for debugging or analysis (e.g., PID parameters, cost, error)."""
        wandb.log({
            "kp": self._pid_kp * self._delta_p,
            "ki": self._pid_i,
            "kd": self._pid_kd * pid_d,
            "cost_penalty": self._cost_penalty,
            "episode_cost_avg": ep_cost_avg,
            "delta": delta,
        })
