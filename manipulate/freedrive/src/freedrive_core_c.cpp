// C API of FreedriveCore for ctypes (simulation/freedrive_mujoco). Not used on the robot.
#include <cstring>
#include <exception>
#include <vector>

#include "walkie_freedrive/freedrive_core.hpp"

using walkie_freedrive::Command;
using walkie_freedrive::FreedriveCore;

namespace
{
struct Handle
{
  FreedriveCore core;
  Command cmd;
};
}  // namespace

extern "C" {

void * wfd_create(
  int n, const int * joint_numbers, const double * kp, const double * kd, const double * lower,
  const double * upper)
{
  try {
    auto * h = new Handle;
    h->core.configure(
      std::vector<int>(joint_numbers, joint_numbers + n), std::vector<double>(kp, kp + n),
      std::vector<double>(kd, kd + n), std::vector<double>(lower, lower + n),
      std::vector<double>(upper, upper + n));
    return h;
  } catch (const std::exception &) {
    return nullptr;
  }
}

void wfd_destroy(void * h) {delete static_cast<Handle *>(h);}

int wfd_set_param(void * h, const char * name, double value)
{
  return static_cast<Handle *>(h)->core.params().set(name, value) ? 1 : 0;
}

int wfd_set_param_array(void * h, const char * name, const double * values, int n)
{
  return static_cast<Handle *>(h)->core.params().set_array(name, values, n) ? 1 : 0;
}

double wfd_get_param(void * h, const char * name)
{
  try {
    return static_cast<Handle *>(h)->core.params().get(name);
  } catch (const std::exception &) {
    return -1.0;
  }
}

int wfd_get_param_array(void * h, const char * name, double * out)
{
  const auto * a = static_cast<Handle *>(h)->core.params().get_array(name);
  if (!a) {
    return 0;
  }
  std::memcpy(out, a->data(), sizeof(double) * a->size());
  return 1;
}

void wfd_start(void * h, const double * q) {static_cast<Handle *>(h)->core.start(q);}

void wfd_set_enabled(void * h, int enabled)
{
  static_cast<Handle *>(h)->core.set_enabled(enabled != 0);
}

// out: 5*n doubles: kp, kd, q, dq, tau (each n long); telemetry: 2*n doubles: friction, wall.
void wfd_update(
  void * h, double dt, const double * q, const double * dq, double * out, double * telemetry)
{
  auto * hd = static_cast<Handle *>(h);
  hd->core.update(dt, q, dq, hd->cmd);
  const std::size_t n = hd->core.size();
  const std::vector<double> * parts[] = {
    &hd->cmd.kp, &hd->cmd.kd, &hd->cmd.q, &hd->cmd.dq, &hd->cmd.tau};
  for (std::size_t k = 0; k < 5; ++k) {
    std::memcpy(out + k * n, parts[k]->data(), sizeof(double) * n);
  }
  if (telemetry) {
    std::memcpy(telemetry, hd->core.friction().data(), sizeof(double) * n);
    std::memcpy(telemetry + n, hd->core.wall().data(), sizeof(double) * n);
  }
}

int wfd_phase(void * h) {return static_cast<int>(static_cast<Handle *>(h)->core.phase());}
double wfd_blend(void * h) {return static_cast<Handle *>(h)->core.blend();}
int wfd_holding(void * h) {return static_cast<Handle *>(h)->core.holding() ? 1 : 0;}
int wfd_enabled(void * h) {return static_cast<Handle *>(h)->core.enabled() ? 1 : 0;}

}  // extern "C"
