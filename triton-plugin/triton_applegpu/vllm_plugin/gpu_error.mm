// Waits for the work of PyTorch's MPS streams up to one point, and reports the
// GPU error of that work. PyTorch reports it only while it waits for all the
// work of a stream. gpu_error.py builds and loads this file.

#include <ATen/mps/MPSStream.h>
#include <c10/util/Exception.h>

#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {
/// Marks a point in the work of some streams.
struct Fence {
  std::vector<int64_t> streams;
  // Is entered once for each stream, and left when its work is done.
  dispatch_group_t group = dispatch_group_create();
  std::mutex mutex;
  std::string error;
};
} // namespace

/// Commits the work of the `count` streams in `streamIds`, and returns a fence
/// after it. applegpu_free_fence deletes the fence.
extern "C" void *applegpu_new_fence(const int64_t *streamIds, size_t count) {
  auto *fence = new std::shared_ptr<Fence>(std::make_shared<Fence>());
  (*fence)->streams.assign(streamIds, streamIds + count);
  for (int64_t streamId : (*fence)->streams) {
    at::mps::MPSStream *stream = at::mps::getStreamByID(streamId);
    std::shared_ptr<Fence> state = *fence;
    dispatch_group_enter(state->group);
    dispatch_sync(stream->queue(), ^{
      @autoreleasepool {
        stream->endKernelCoalescing();
        // Reads the error of this command buffer itself, because PyTorch adds
        // its own handler to it later, so that one runs after this one.
        [stream->commandBuffer()
            addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
              if (buffer.status == MTLCommandBufferStatusError) {
                std::lock_guard<std::mutex> lock(state->mutex);
                NSString *text = buffer.error.localizedDescription;
                state->error = text ? text.UTF8String : "unknown GPU error";
              }
              dispatch_group_leave(state->group);
            }];
        stream->synchronize(at::mps::SyncType::COMMIT);
      }
    });
  }
  return fence;
}

/// Waits for the work before the fence. Copies the message of its GPU error
/// into `message`, of `size` bytes, and returns true if there was one. Metal
/// runs the handlers of a queue in order, so PyTorch has by then stored the
/// errors of the earlier command buffers of each stream.
extern "C" bool applegpu_wait_fence(void *handle, char *message, size_t size) {
  Fence &fence = **static_cast<std::shared_ptr<Fence> *>(handle);
  dispatch_group_wait(fence.group, DISPATCH_TIME_FOREVER);
  try {
    for (int64_t streamId : fence.streams)
      at::mps::getStreamByID(streamId)->checkLastError();
  } catch (const c10::Error &error) {
    strlcpy(message, error.what_without_backtrace(), size);
    return true;
  } catch (const std::exception &error) {
    strlcpy(message, error.what(), size);
    return true;
  }
  std::lock_guard<std::mutex> lock(fence.mutex);
  strlcpy(message, fence.error.c_str(), size);
  return !fence.error.empty();
}

/// Deletes a fence. Its handlers keep what they use until they have run.
extern "C" void applegpu_free_fence(void *handle) {
  delete static_cast<std::shared_ptr<Fence> *>(handle);
}
