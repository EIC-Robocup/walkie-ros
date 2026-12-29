#include "cubemars_hardware/can.hpp"

#include <cerrno>
#include <cstring>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "rclcpp/rclcpp.hpp"

namespace cubemars_hardware
{
bool CanSocket::connect(std::string can_itf, const std::vector<canid_t> & can_ids, canid_t can_mask)
{
  if (socket_ >= 0) {
    disconnect();
  }

  // open socket
  socket_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (socket_ < 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Could not create socket: %s", std::strerror(errno));
    return false;
  }

  // get CAN interface index
  struct ifreq ifr;
  std::memset(&ifr, 0, sizeof(ifr));
  std::strncpy(ifr.ifr_name, can_itf.c_str(), IFNAMSIZ - 1);
  if (ioctl(socket_, SIOCGIFINDEX, &ifr) < 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Could not find CAN interface '%s': %s", can_itf.c_str(), std::strerror(errno));
    disconnect();
    return false;
  }

  // bind CAN interface
  struct sockaddr_can addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (bind(socket_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Could not bind CAN interface '%s': %s", can_itf.c_str(), std::strerror(errno));
    disconnect();
    return false;
  }

  // filter extended CAN IDs at the kernel level so multiple ros2_control
  // hardware components can cleanly share one SocketCAN bus (e.g. can2).
  can_mask_ = can_mask;
  if (!can_ids.empty()) {
    std::vector<struct can_filter> rfilter(can_ids.size());
    for (std::size_t i = 0; i < can_ids.size(); i++) {
      rfilter[i].can_id = can_ids[i] | CAN_EFF_FLAG;
      rfilter[i].can_mask = can_mask_ | CAN_EFF_FLAG;
    }
    if (setsockopt(
        socket_, SOL_CAN_RAW, CAN_RAW_FILTER, rfilter.data(),
        rfilter.size() * sizeof(struct can_filter)) < 0)
    {
      RCLCPP_ERROR(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Could not set CAN_RAW_FILTER on '%s': %s", can_itf.c_str(), std::strerror(errno));
      disconnect();
      return false;
    }
  }

  // write zero-length test message to confirm bus is up
  if (!write_message(0, nullptr, 0)) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Test message failed on CAN interface '%s'", can_itf.c_str());
    disconnect();
    return false;
  }

  return true;
}

bool CanSocket::disconnect()
{
  if (socket_ < 0) {
    return true;
  }
  const int fd = socket_;
  socket_ = -1;
  if (close(fd) < 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Could not close CAN socket: %s", std::strerror(errno));
    return false;
  }
  return true;
}

bool CanSocket::read_nonblocking(std::uint32_t & id, std::uint8_t data[], std::uint8_t & len)
{
  if (socket_ < 0) {
    return false;
  }
  struct can_frame frame;
  if (recv(socket_, &frame, sizeof(struct can_frame), MSG_DONTWAIT) < 0) {
    if (errno != EAGAIN && errno != EWOULDBLOCK) {
      RCLCPP_ERROR(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Could not read CAN socket: %s", std::strerror(errno));
    }
    return false;
  }

  const std::uint8_t copy_len = frame.len > 8 ? 8 : frame.len;
  if (copy_len > 0) {
    std::memcpy(data, frame.data, copy_len);
  }
  id = frame.can_id & can_mask_;
  len = copy_len;

  return true;
}

bool CanSocket::write_message(std::uint32_t id, const std::uint8_t data[], std::uint8_t len)
{
  if (socket_ < 0 || len > 8) {
    return false;
  }
  struct can_frame frame;
  std::memset(&frame, 0, sizeof(frame));
  frame.can_id = id | CAN_EFF_FLAG;
  frame.len = len;
  if (len > 0 && data != nullptr) {
    std::memcpy(frame.data, data, len);
  }
  if (write(socket_, &frame, sizeof(struct can_frame)) != sizeof(struct can_frame)) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Could not write message to CAN socket: %s", std::strerror(errno));
    return false;
  }
  return true;
}
}  // namespace cubemars_hardware
