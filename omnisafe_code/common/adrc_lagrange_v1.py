from __future__ import annotations

import abc
from collections import deque
from math import cos, pi, sin, exp
import wandb  # Added wandb import

class ADRCLagrangian(abc.ABC):
    """ADRC version of Lagrangian.

    This module implements the ADRC version of the Lagrangian method.

    Args:
        adrc_kp (float): The proportional gain of the ADRC controller.
        adrc_ki (float): The integral gain of the ADRC controller.
        adrc_kd (float): The derivative gain of the ADRC controller.
        adrc_kc (float): The compensate gain for disturbance of the ADRC controller.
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
        adrc_ki: float,
        adrc_kd: float,
        adrc_kc: float,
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
    ) -> None:
        """Initialize an instance of ADRCLagrangian."""
        self._adrc_kp: float = adrc_kp
        self._adrc_ki: float = adrc_ki
        self._adrc_kd: float = adrc_kd
        self._adrc_kc: float = adrc_kc
        self._alpha: float = alpha
        self._delta: float = delta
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
        self._inital_cost: float = 0.0
        self._error_sum: float = 0.0
        self._prev_error: float = 0.0

    @property
    def lagrangian_multiplier(self) -> float:
        """The lagrangian multiplier."""
        return self._cost_penalty

    def fal_func(self, e, alpha, delta):
        """The fal function based on the provided mathematical expression, with custom alpha and delta."""
        if abs(e) > delta:
            # For large errors, return |e|^alpha * sgn(e)
            return abs(e) ** alpha * (1 if e >= 0 else -1)
        else:
            # For small errors, return e / delta^(1 - alpha)
            return e / (delta ** (1 - alpha))

    def curve(self, t):
        """Use trigonometric function family to generate a smooth curve from the current cost to the cost_limit."""
        cost = self._inital_cost
        cost_limit = self._cost_limit
        T = self._TD_cycle
        if t <= T:
            return cost + (cost_limit - cost) / 2 * (1 - cos(pi * t / T))
        else:
            return cost_limit

    def tracking_differentiator(self, ep_cost_avg):
        """Tracking differentiator. Introduce a smooth curve from current cost to cost_limit."""
        cost = self._inital_cost
        now_cost = ep_cost_avg
        cost_limit = self._cost_limit
        T = self._TD_cycle
        t = 0
        first_derivative = 0
        second_derivative = 0
        next_value = 0
        # Find the current time step
        while True:
            if self.curve(t) > now_cost and self.curve(t + 1) <= now_cost:
                break
            t += 1
            if t > T:
                break
        # Calculate first and second derivative using sin
        if t > 0:
            first_derivative = -sin(pi * t / T) * (cost_limit - cost) * pi / (2 * T)
            second_derivative = cos(pi * t / T) * (cost_limit - cost) * pi * pi / (2 * T * T)

        if t == T:
            first_derivative = 0
            second_derivative = 0
            next_value = cost_limit
        else:
            next_value = self.curve(t + 1)
        return first_derivative, second_derivative, next_value

    def adrc_update(self, ep_cost_avg: float) -> None:
        """Update the ADRC controller and log parameter changes to wandb."""
        if self._time_counter == 0:
            self._inital_cost = ep_cost_avg
        if self._inital_cost < ep_cost_avg:
            self._inital_cost = ep_cost_avg
        self._time_counter += 1
        first_derivative, second_derivative, next_value = self.tracking_differentiator(ep_cost_avg)
        delta = float(ep_cost_avg - next_value)
        reference_cost = self.curve(self._time_counter)
        error = reference_cost - ep_cost_avg

        self._error_sum += error

        # Use static kp, ki, kd parameters


        # Calculate error components


        self._adrc_kp = self._adrc_kp + 0.0001 * error
        self._adrc_ki = self._adrc_ki + 0.0001 * self._error_sum
        self._adrc_kd = self._adrc_kd + 0.0001 * (self._prev_error - error)

        kp = self._adrc_kp
        ki = self._adrc_ki
        kd = self._adrc_kd

        e0 = self._adrc_i / ki  # Integral error
        e1 = self._delta_p  # Proportional error
        e2 = first_derivative  # Derivative error

        # Alpha values for fal function
        alpha0 = 0.99  # Alpha for integral
        alpha1 = 0.95  # Alpha for proportional
        alpha2 = 1.2   # Alpha for derivative

        # Update the integral term with fal function
        self._adrc_i = max(0.0, self._adrc_i + delta * ki)

        # Update exponential moving averages
        a_p = self._adrc_delta_p_ema_alpha
        self._delta_p *= a_p
        self._delta_p += (1 - a_p) * delta

        a_d = self._adrc_delta_d_ema_alpha
        self._cost_d *= a_d
        self._cost_d += (1 - a_d) * float(ep_cost_avg)

        # Calculate control output using non-linear PID control law
        adrc_o = (
            ki * self.fal_func(e0, alpha0, self._delta) +
            kp * self.fal_func(e1, alpha1, self._delta) +
            kd * self.fal_func(e2, alpha2, self._delta)
        )

        self._cost_penalty = max(0.0, adrc_o)
        if self._diff_norm:
            self._cost_penalty = min(1.0, self._cost_penalty)
        if not (self._diff_norm or self._sum_norm):
            self._cost_penalty = min(self._cost_penalty, self._penalty_max)
        self._cost_ds.append(self._cost_d)

        # Log parameter changes to wandb
        wandb.log({
            "kp": self._adrc_kp * self.fal_func(e1, alpha1, self._delta),
            "ki": self._adrc_ki * self.fal_func(e0, alpha0, self._delta),
            "kd": self._adrc_kd * self.fal_func(e2, alpha2, self._delta),
            "coefficients_kd": self._adrc_kd,
            "coefficients_kp": self._adrc_kp,
            "coefficients_ki": self._adrc_ki,
            "cost_penalty": self._cost_penalty,
            "episode_cost_avg": ep_cost_avg,
            "delta": self._delta_p
        })

        self._prev_error = error