// Drives one joint through the jointfit identification profile and logs t,cmd,q to CSV.
// Commands go out as std_msgs/Float64MultiArray (ros2_control forward_command_controller);
// positions come from /joint_states. Aborts and holds if the joint leaves its safety window.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "jointfit_bench/excitation.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

class ExcitationNode : public rclcpp::Node
{
public:
  ExcitationNode()
  : Node("jointfit_excitation")
  {
    joint_ = declare_parameter("joint", "joint1");
    position_mode_ = declare_parameter("mode", "position") == "position";
    amplitude_ = declare_parameter("amplitude", 0.5);       // rad (position) or N·m (torque)
    duration_ = declare_parameter("duration", 12.0);
    excursion_ = declare_parameter("max_excursion", 1.5);   // rad from start before aborting
    output_ = declare_parameter("output", "jointfit_train.csv");
    const double rate = declare_parameter("rate_hz", 500.0);
    period_ = std::chrono::nanoseconds(static_cast<int64_t>(1e9 / rate));
    pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
      declare_parameter("command_topic", "/forward_position_controller/commands"), 10);
    sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr m) {on_state(*m);});
    RCLCPP_INFO(get_logger(), "waiting for %s on /joint_states", joint_.c_str());
  }

private:
  struct Row { double t, cmd, q; };

  void on_state(const sensor_msgs::msg::JointState & m)
  {
    const auto it = std::find(m.name.begin(), m.name.end(), joint_);
    const auto i = static_cast<size_t>(it - m.name.begin());
    if (it == m.name.end() || i >= m.position.size() || done_) {return;}
    const double q = m.position[i];
    if (!timer_) {
      offset_ = position_mode_ ? q : 0.0;
      q0_ = q;
      cmd_ = offset_;
      start_ = now();
      timer_ = create_wall_timer(period_, [this] {tick();});
      RCLCPP_INFO(get_logger(), "start: q0=%.4f rad, %.1f s profile, amplitude %.3f", q, duration_, amplitude_);
      return;
    }
    if (std::abs(q - q0_) > excursion_) {
      RCLCPP_ERROR(get_logger(), "joint moved %.3f rad from start (limit %.3f): aborting", q - q0_, excursion_);
      finish(false);
      return;
    }
    rows_.push_back({(now() - start_).seconds(), cmd_, q});
  }

  void tick()
  {
    const double t = (now() - start_).seconds();
    if (t > duration_ + 0.5) {finish(true); return;}
    cmd_ = offset_ + amplitude_ * jointfit_bench::excitation(t, duration_);
    publish(cmd_);
  }

  void publish(double c)
  {
    std_msgs::msg::Float64MultiArray msg;
    msg.data = {c};
    pub_->publish(msg);
  }

  void finish(bool ok)
  {
    done_ = true;
    timer_->cancel();
    publish(offset_);  // hold start position / zero torque
    std::ofstream f(output_);
    f << "t,cmd,q\n";
    f.precision(9);
    for (const auto & r : rows_) {f << r.t << ',' << r.cmd << ',' << r.q << '\n';}
    RCLCPP_INFO(get_logger(), "%s: wrote %zu rows to %s", ok ? "done" : "ABORTED", rows_.size(), output_.c_str());
    rclcpp::shutdown();
  }

  std::string joint_, output_;
  bool position_mode_{true}, done_{false};
  double amplitude_{}, duration_{}, excursion_{}, offset_{}, q0_{}, cmd_{};
  std::chrono::nanoseconds period_{};
  rclcpp::Time start_;
  std::vector<Row> rows_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ExcitationNode>());
  return 0;
}
