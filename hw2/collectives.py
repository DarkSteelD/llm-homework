import torch
import torch.distributed as dist


def ring_reduce_scatter(tensor):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if tensor.numel() % world_size:
        raise ValueError("Размер тензора должен делиться на число процессов.")
    chunks = [chunk.clone() for chunk in tensor.chunk(world_size)]

    left = (rank - 1) % world_size
    right = (rank + 1) % world_size
    for step in range(world_size - 1):
        # Этот сдвиг оставляет окончательную сумму в chunks[rank].
        send_idx = (rank - step - 1) % world_size
        recv_idx = (rank - step - 2) % world_size
        received = torch.empty_like(chunks[recv_idx])
        request = dist.isend(chunks[send_idx], dst=right)
        dist.recv(received, src=left)
        request.wait()
        chunks[recv_idx].add_(received)

    return chunks[rank]


def ring_all_gather(shard):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    chunks = [torch.empty_like(shard) for _ in range(world_size)]
    chunks[rank].copy_(shard)

    left = (rank - 1) % world_size
    right = (rank + 1) % world_size
    for step in range(world_size - 1):
        send_idx = (rank - step) % world_size
        recv_idx = (rank - step - 1) % world_size
        request = dist.isend(chunks[send_idx], dst=right)
        dist.recv(chunks[recv_idx], src=left)
        request.wait()

    return torch.cat(chunks)


def ring_all_reduce(tensor):
    return ring_all_gather(ring_reduce_scatter(tensor))
