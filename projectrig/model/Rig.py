from projectrig.model.Joint import Joint


class Rig:
    def __init__(self, root_joint: Joint):
        self.root_joint = root_joint
