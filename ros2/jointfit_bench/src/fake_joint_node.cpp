// Stand-in for real hardware: one joint stepped like MuJoCo at 1 kHz, with transport delay.
// Lets the excitation -> CSV -> jointfit loop run end to end with known ground truth.
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <string>
#include <utility>

#include "jointfit_bench/actuator.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

using namespace std::chrono_literals;

class FakeJoint : public rclcpp::Node
{
public:
  FakeJoint()
  : Node("jointfit_fake_joint")
  {
    joint_ = declare_parameter("joint", "joint1");
    act_.position_mode = declare_parameter("mode", "position") == "position";
    act_.armature = declare_parameter("armature", 0.05);
    act_.damping = declare_parameter("damping", 0.1);
    act_.frictionloss = declare_parameter("frictionloss", 0.5);
    act_.kp = declare_parameter("kp", 60.0);
    act_.kv = declare_parameter("kv", 1.5);
    act_.tau_max = declare_parameter("tau_max", 15.0);
    delay_ = declare_parameter("delay", 0.01);
    sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      declare_parameter("command_topic", "/forward_position_controller/commands"), 10,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr m) {
        if (!m->data.empty()) {cmds_.emplace_back(sim_t_, m->data[0]);}
      });
    pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", rclcpp::SensorDataQoS());
    last_ = now();
    timer_ = create_wall_timer(1ms, [this] {tick();});
  }

private:
  void tick()
  {
    // Catch up in exact 1 ms substeps so timer jitter does not change the physics.
    const double elapsed = (now() - last_).seconds();
    const int n = static_cast<int>(elapsed / kDt);
    for (int i = 0; i < n; ++i) {
      while (!cmds_.empty() && cmds_.front().first <= sim_t_ - delay_) {
        hold_ = cmds_.front().second;  // zero-order hold of the newest command old enough to have arrived
        cmds_.pop_front();
      }
      act_.step(std::isnan(hold_) ? (act_.position_mode ? act_.q : 0.0) : hold_, kDt);
      sim_t_ += kDt;
    }
    last_ = last_ + rclcpp::Duration::from_seconds(n * kDt);
    sensor_msgs::msg::JointState js;
    js.header.stamp = now();
    js.name = {joint_};
    js.position = {act_.q};
    js.velocity = {act_.v};
    pub_->publish(js);
  }

  static constexpr double kDt = 0.001;
  std::string joint_;
  jointfit_bench::Actuator act_;
  double delay_{}, sim_t_{0.0}, hold_{std::nan("")};
  std::deque<std::pair<double, double>> cmds_;
  rclcpp::Time last_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FakeJoint>());
  rclcpp::shutdown();
  return 0;
}
