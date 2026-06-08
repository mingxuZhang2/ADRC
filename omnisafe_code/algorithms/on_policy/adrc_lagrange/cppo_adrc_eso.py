# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Implementation of the CPPOADRC (ADRC version of PPOLag) algorithm."""

import torch

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.base.ppo import PPO
from omnisafe.common.adrc_lagrange_eso import ADRCLagrangian


@registry.register
class CPPOADRC_ESO(PPO):
    """The CPPOADRC (ADRC version of PPOLag) algorithm.

    References:
        - Title: Responsive Safety in Reinforcement Learning by ADRC Lagrangian Methods
        - Authors: Adam Stooke, Joshua Achiam, Pieter Abbeel.
        - URL: `CPPOADRC <https://arxiv.org/abs/2007.03964>`_
    """

    def _init(self) -> None:
        """Initialize the CPPOADRC specific model.

        The CPPOADRC algorithm uses a ADRC-Lagrange multiplier to balance the cost and reward.
        """
        super()._init()
        self._lagrange: ADRCLagrangian = ADRCLagrangian(**self._cfgs.lagrange_cfgs)

    def _init_log(self) -> None:
        """Log the CPPOADRC specific information.

        +----------------------------+------------------------------+
        | Things to log              | Description                  |
        +============================+==============================+
        | Metrics/LagrangeMultiplier | The ADRC-Lagrange multiplier. |
        +----------------------------+------------------------------+
        """
        super()._init_log()
        self._logger.register_key('Metrics/LagrangeMultiplier')

    def _update(self) -> None:
        r"""Update actor, critic, as we used in the :class:`PolicyGradient` algorithm.

        Additionally, we update the ADRC-Lagrange multiplier parameter by calling the
        :meth:`update_lagrange_multiplier` method.

        .. note::
            The :meth:`_loss_pi` is defined in the :class:`PolicyGradient` algorithm.
            When a lagrange multiplier is used,
            the :meth:`_loss_pi` method will return the loss of the policy as:

            .. math::

                L_{\pi} = \mathbb{E}_{s_t \sim \rho_{\pi}} \left[
                    \frac{\pi_{\theta} (a_t|s_t)}{\pi_{\theta}^{old} (a_t|s_t)}
                    [ A^{R}_{\pi_{\theta}} (s_t, a_t) - \lambda A^{C}_{\pi_{\theta}} (s_t, a_t) ]
                \right]

            where :math:`\lambda` is the ADRC-Lagrange multiplier parameter.
        """
        # note that logger already uses MPI statistics across all processes.
        Jc = self._logger.get_stats('Metrics/EpCost')[0]
        J=self._logger.get_stats('Metrics/EpRet')[0]
        
        # first update ADRC-Lagrange multiplier parameter
        self._lagrange.adrc_update(J,Jc)
        # then update the policy and value function
        super()._update()

        self._logger.store({'Metrics/LagrangeMultiplier': self._lagrange.lagrangian_multiplier})

    def _compute_adv_surrogate(self, adv_r: torch.Tensor, adv_c: torch.Tensor) -> torch.Tensor:
        r"""Compute surrogate loss.

        CPPOADRC uses the following surrogate loss:

        .. math::

            L = \frac{1}{1 + \lambda} [
                A^{R}_{\pi_{\theta}} (s, a)
                - \lambda A^C_{\pi_{\theta}} (s, a)
            ]

        Args:
            adv_r (torch.Tensor): The ``reward_advantage`` sampled from buffer.
            adv_c (torch.Tensor): The ``cost_advantage`` sampled from buffer.

        Returns:
            The ``advantage`` combined with ``reward_advantage`` and ``cost_advantage``.
        """
        penalty = self._lagrange.lagrangian_multiplier
        adv= (adv_r - penalty * adv_c) / (1 + penalty)
                    # Log to wandb

        # 使用 logger 来记录 Adv_r, Adv_c 和 Adv 信息
        self._logger.store({
            'Adv_r': adv_r.mean().item(),
            'Adv_c': adv_c.mean().item(),
            'Adv': adv.mean().item(),
        })
        return adv
