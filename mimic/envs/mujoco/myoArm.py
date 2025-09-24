import numpy as np
from dm_control import mjcf
from mimic.motion_util import PoseAndVelocity


BODIES = ['IFtip','MFtip','RFtip','LFtip','THtip']
FINGERTIP_INDICES = [0,1,2,3,4]
BODY_TYPE = 'geom'

class Physics(mjcf.Physics):
    @property
    def body_poses(self):
        pos, rot, lvel, avel = [], [], [], []
        for b in BODIES:
            b = 'adroit/{}'.format(b)
            pos.append(self.named.data.geom_xpos[b][None])
            rot.append(self.named.data.xquat[b][None])
            lv, av = self.data.object_velocity(b, BODY_TYPE)
            lvel.append(lv[None])
            avel.append(av[None])
        pos, rot, lvel, avel = [np.concatenate(ar, 0) for ar in (pos, rot, lvel, avel)]
        return PoseAndVelocity(pos, rot, lvel, avel)

    @property
    def fingertip_indices(self):
        return list(FINGERTIP_INDICES)

    @property
    def n_hand_contacts(self):
        num = 0
        for c in self.data.contact:
            name1 = self.model.id2name(c.geom1, 'geom')
            name2 = self.model.id2name(c.geom2, 'geom')

            contact1 = 'adroit' in name1 and '_contact' in name2
            contact2 = 'adroit' in name2 and '_contact' in name1
            contact3 = 'adroit' in name1 and 'adroit' in name2
            if contact1 or contact2 or contact3:
                num += 1
        return num

    def set_control(self, action):
        super().set_control(action)
        # applies gravity compensation to robot joints
        self.named.data.qfrc_applied[:30] = self.named.data.qfrc_bias[:30]
