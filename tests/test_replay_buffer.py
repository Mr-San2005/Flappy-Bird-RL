from memory.replay_buffer import ReplayBuffer

buffer = ReplayBuffer(capacity=5)

for i in range(7):
    buffer.push(
        state=i,
        action=i % 2,
        reward=i * 0.1,
        next_state=i + 1,
        done=False
    )

print("Buffer size:", len(buffer))

sample = buffer.sample(3)

print("\nSampled Experiences:")

for experience in sample:
    print(experience)   