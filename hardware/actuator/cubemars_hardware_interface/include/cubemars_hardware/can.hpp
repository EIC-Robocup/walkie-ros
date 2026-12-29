#ifndef CUBEMARS_HARDWARE__CAN_HPP_
#define CUBEMARS_HARDWARE__CAN_HPP_

#include <cstdint>
#include <string>
#include <vector>
#include <linux/can.h>

namespace cubemars_hardware
{

/**
 * @brief SocketCAN interface for extended frame format
 */
class CanSocket
{
public:
  /**
   * @brief Connect to CAN bus
   * @param can_itf CAN interface name
   * @param can_ids CAN IDs of interest (extended 29-bit IDs without CAN_EFF_FLAG)
   * @param can_mask CAN IDs mask (without CAN_EFF_FLAG)
   * @return true on success
   */
  bool connect(std::string can_itf, const std::vector<canid_t> & can_ids, canid_t can_mask);

  /**
   * @brief Disconnect from CAN bus
   * @return true on success
   */
  bool disconnect();

  /**
   * @brief Write message to CAN bus
   * @param id CAN extended identifier
   * @param data Data to be transmitted
   * @param len Number of bytes of data (0-8)
   * @return true on success
   */
  bool write_message(std::uint32_t id, const std::uint8_t data[], std::uint8_t len);

  /**
   * @brief Read message from CAN bus without blocking
   * @param id CAN extended identifier (masked with can_mask)
   * @param data Data to be received
   * @param len Received number of bytes of data (0-8)
   * @return true on success
   */
  bool read_nonblocking(std::uint32_t & id, std::uint8_t data[], std::uint8_t & len);

private:
  int socket_{-1};
  std::uint32_t can_mask_{0};
};

}  // namespace cubemars_hardware

#endif  // CUBEMARS_HARDWARE__CAN_HPP_
