FROM ros:jazzy-ros-base
WORKDIR /ws
COPY ros2/jointfit_bench src/jointfit_bench
RUN . /opt/ros/jazzy/setup.sh \
 && colcon build --packages-select jointfit_bench --event-handlers console_direct- \
 && colcon test --packages-select jointfit_bench --event-handlers console_direct- \
 && colcon test-result --verbose
CMD ["bash", "-c", ". install/setup.bash && ros2 launch jointfit_bench bench.launch.py output:=/out/bench_train.csv"]
