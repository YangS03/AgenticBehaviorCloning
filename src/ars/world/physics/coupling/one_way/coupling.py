# SPDX-License-Identifier: Apache-2.0
"""Pinned one-way MuJoCo/VBD ordering over one model and the existing owner loop."""
import warp as wp


class OneWay:
    contact_observables = None

    def __init__(self,model,rigid,soft,collision):
        self.model,self.rigid,self.soft,self.collision=model,rigid,soft,collision
        self.contacts=collision.contacts()
        self._previous=wp.clone(model.body_q)

    def notify_model_changed(self, flags):
        self.rigid.notify_model_changed(flags)
        self.soft.notify_model_changed(flags)

    @property
    def mjw_data(self):
        return self.rigid.mjw_data

    def step(self,state_in,state_out,control,contacts,dt):
        wp.copy(self._previous,state_in.body_q)
        self.rigid.step(state_in,state_out,control,None,dt)
        wp.copy(state_in.body_q,state_out.body_q)
        self.collision.collide(state_in,self.contacts)
        wp.copy(state_in.body_q,self._previous)
        self.soft.step(state_in,state_out,control,self.contacts,dt,observables=self.contact_observables)

    def reset(self,state):
        self.rigid.reset(state)
        self.soft.reset(state)
