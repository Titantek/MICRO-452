"""Thymio connection through tdmclient (Thymio Suite / Thymio Device Manager must be running)."""

import asyncio


class Thymio:
    VARIABLES = {"prox.horizontal", "motor.left.speed", "motor.right.speed"}

    def __init__(self, client, node):
        self.client = client
        self.node = node

    @classmethod
    async def connect(cls, timeout=10.0):
        """Connect to the first Thymio, lock it and start receiving its variables."""
        from tdmclient import ClientAsync
        client = ClientAsync()
        node = await client.wait_for_node(timeout=timeout)
        if node is None:
            raise RuntimeError("No Thymio found: is it on, and is Thymio Suite running?")
        await node.lock()
        await node.wait_for_variables(cls.VARIABLES)
        return cls(client, node)

    def poll(self):
        """Process the messages received from the robot (updates prox / wheel speeds)."""
        self.client.process_waiting_messages()

    def prox(self):
        """Five front horizontal proximity sensors (far left .. far right)."""
        return list(self.node.var["prox.horizontal"][:5])

    def wheel_speeds(self):
        """Measured (left, right) wheel speeds in Thymio units."""
        return self.node.var["motor.left.speed"][0], self.node.var["motor.right.speed"][0]

    async def set_motors(self, left, right):
        await self.node.set_variables({"motor.left.target": [int(left)], "motor.right.target": [int(right)]})

    async def stop(self):
        await self.set_motors(0, 0)

    async def sleep(self, seconds):
        """Wait while still processing the robot's messages."""
        if seconds > 0:
            await self.client.sleep(seconds)

    async def close(self):
        try:
            await self.stop()
        finally:
            await self.node.unlock()


async def sleep(thymio, seconds):
    if thymio is not None:
        await thymio.sleep(seconds)
    elif seconds > 0:
        await asyncio.sleep(seconds)
