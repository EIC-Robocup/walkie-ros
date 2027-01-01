// RViz panel for the freedrive state node (walkie_freedrive, freedrive.py --joy):
// one button that calls /freedrive/set, labelled after /freedrive/state.
#include <memory>

#include <QLabel>
#include <QPushButton>
#include <QString>
#include <QTimer>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>

namespace walkie_freedrive_rviz
{

class FreedrivePanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit FreedrivePanel(QWidget * parent = nullptr)
  : rviz_common::Panel(parent), button_(new QPushButton(this)), label_(new QLabel(this))
  {
    button_->setMinimumHeight(48);
    label_->setWordWrap(true);
    auto * layout = new QVBoxLayout(this);
    layout->addWidget(button_);
    layout->addWidget(label_);
    layout->addStretch();
    show_state();
  }

  void onInitialize() override
  {
    node_ = getDisplayContext()->getRosNodeAbstraction().lock()->get_raw_node();
    client_ = node_->create_client<std_srvs::srv::SetBool>("/freedrive/set");
    // queued: the ROS callback need not run in the GUI thread
    connect(this, &FreedrivePanel::stateReceived, this, &FreedrivePanel::onState, Qt::QueuedConnection);
    subscription_ = node_->create_subscription<std_msgs::msg::String>(
      "/freedrive/state", rclcpp::QoS(1).transient_local(),
      [this](const std_msgs::msg::String & msg) {Q_EMIT stateReceived(QString::fromStdString(msg.data));});
    connect(button_, &QPushButton::clicked, this, &FreedrivePanel::onClicked);
    auto * timer = new QTimer(this);
    connect(timer, &QTimer::timeout, this, &FreedrivePanel::show_state);
    timer->start(500);
  }

Q_SIGNALS:
  void stateReceived(const QString & state);

private Q_SLOTS:
  void onState(const QString & state)
  {
    state_ = state;
    show_state();
  }

  void onClicked()
  {
    if (!rclcpp::ok()) {
      return;
    }
    auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
    request->data = state_ == "OFF";
    client_->async_send_request(request);
  }

  void show_state()
  {
    // the service, not the latched state, says whether the node is still there
    // after Ctrl+C the node is gone while the window still exists: asking it then throws
    const bool ready = client_ && rclcpp::ok() && client_->service_is_ready() && !state_.isEmpty();
    button_->setEnabled(ready);
    if (!ready) {
      button_->setText("Freedrive unavailable");
      button_->setStyleSheet("");
      label_->setText("The freedrive node is not running.");
      return;
    }
    const bool off = state_ == "OFF";
    button_->setText(off ? "Freedrive ON (stops the robot)" : "Freedrive OFF");
    button_->setStyleSheet(off ? "" : "background-color: #c62828; color: white; font-weight: bold;");
    QString text = "State: " + state_;
    if (state_ == "STARTING") {
      text += "\nDo not touch the arms.";
    } else if (state_ == "FREEDRIVE") {
      text += "\nArms can be guided by hand, base blocked.";
    } else if (state_ == "STOPPED") {
      text += "\nRobot stopped, arms NOT free.";
    }
    label_->setText(text + "\nNot an emergency stop.");
  }

private:
  QPushButton * button_;
  QLabel * label_;
  QString state_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr client_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
};

}  // namespace walkie_freedrive_rviz

PLUGINLIB_EXPORT_CLASS(walkie_freedrive_rviz::FreedrivePanel, rviz_common::Panel)

#include "freedrive_panel.moc"
