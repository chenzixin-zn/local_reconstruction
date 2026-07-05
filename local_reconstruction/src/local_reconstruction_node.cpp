#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <open3d/Open3D.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <local_reconstruction_msgs/msg/b_box3_d.hpp>
#include <local_reconstruction_msgs/msg/normal_filter_params.hpp>
#include <local_reconstruction_msgs/srv/start_reconstruction.hpp>
#include <local_reconstruction_msgs/srv/stop_reconstruction.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>

namespace
{
using Image = sensor_msgs::msg::Image;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using BBox3D = local_reconstruction_msgs::msg::BBox3D;
using NormalFilterParams = local_reconstruction_msgs::msg::NormalFilterParams;
using StartReconstruction = local_reconstruction_msgs::srv::StartReconstruction;
using StopReconstruction = local_reconstruction_msgs::srv::StopReconstruction;

struct AxisAlignedBox
{
  Eigen::Vector3d min{ Eigen::Vector3d::Zero() };
  Eigen::Vector3d max{ Eigen::Vector3d::Zero() };
};

struct FrameCounters
{
  uint32_t received_frame_count{ 0 };
  uint32_t synchronized_frame_count{ 0 };
  uint32_t dropped_by_tf{ 0 };
  uint32_t dropped_by_encoding_or_size{ 0 };
  uint32_t dropped_by_invalid_depth{ 0 };
  uint32_t integrated_frame_count{ 0 };
  std::string last_drop_reason;
};

struct OfflineFrame
{
  cv::Mat color_rgb;
  cv::Mat depth;
  Eigen::Matrix4d extrinsic{ Eigen::Matrix4d::Identity() };
};

struct SessionState
{
  bool active{ false };
  bool live{ true };
  std::string tracking_frame;
  std::string relative_frame;
  BBox3D original_bbox;
  AxisAlignedBox original_bbox_relative;
  AxisAlignedBox integration_bbox_relative;
  float voxel_length{ 0.0F };
  float sdf_trunc{ 0.0F };
  float depth_scale{ 1000.0F };
  float depth_trunc{ 0.0F };
  bool convert_rgb_to_intensity{ false };
  std::string depth_encoding;
  uint32_t width{ 0 };
  uint32_t height{ 0 };
  double integration_bbox_margin_m{ 0.02 };
  int min_integrated_frames{ 10 };
  double min_depth_m{ 0.0 };
  bool enable_depth_preprocess{ true };
  bool enable_bilateral_filter{ true };
  int bilateral_d{ 5 };
  double bilateral_sigma_depth_m{ 0.02 };
  double bilateral_sigma_space_px{ 3.0 };
  FrameCounters counters;
  std::vector<OfflineFrame> offline_frames;
  std::unique_ptr<open3d::camera::PinholeCameraIntrinsic> intrinsic;
  std::unique_ptr<open3d::pipelines::integration::ScalableTSDFVolume> tsdf_volume;
};

bool stamp_is_zero(const builtin_interfaces::msg::Time& stamp)
{
  return stamp.sec == 0 && stamp.nanosec == 0;
}

double stamp_seconds(const builtin_interfaces::msg::Time& stamp)
{
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1.0e-9;
}

bool finite_point(const geometry_msgs::msg::Point& point)
{
  return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

bool finite_vector(const geometry_msgs::msg::Vector3& vector)
{
  return std::isfinite(vector.x) && std::isfinite(vector.y) && std::isfinite(vector.z);
}

geometry_msgs::msg::Point make_point(double x, double y, double z)
{
  geometry_msgs::msg::Point point;
  point.x = x;
  point.y = y;
  point.z = z;
  return point;
}

std_msgs::msg::ColorRGBA make_color(float r, float g, float b, float a)
{
  std_msgs::msg::ColorRGBA color;
  color.r = r;
  color.g = g;
  color.b = b;
  color.a = a;
  return color;
}

std::array<geometry_msgs::msg::Point, 8>
make_corners(const geometry_msgs::msg::Point& min_pt, const geometry_msgs::msg::Point& max_pt)
{
  return {
    make_point(min_pt.x, min_pt.y, min_pt.z),
    make_point(min_pt.x, min_pt.y, max_pt.z),
    make_point(min_pt.x, max_pt.y, min_pt.z),
    make_point(min_pt.x, max_pt.y, max_pt.z),
    make_point(max_pt.x, min_pt.y, min_pt.z),
    make_point(max_pt.x, min_pt.y, max_pt.z),
    make_point(max_pt.x, max_pt.y, min_pt.z),
    make_point(max_pt.x, max_pt.y, max_pt.z),
  };
}

bool contains(const AxisAlignedBox& box, const Eigen::Vector3d& point)
{
  return point.x() >= box.min.x() && point.y() >= box.min.y() && point.z() >= box.min.z() &&
         point.x() <= box.max.x() && point.y() <= box.max.y() && point.z() <= box.max.z();
}

std::string json_escape(const std::string& input)
{
  std::ostringstream out;
  for (const char c : input) {
    switch (c) {
      case '\\':
        out << "\\\\";
        break;
      case '"':
        out << "\\\"";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        out << c;
        break;
    }
  }
  return out.str();
}

std::string quote(const std::string& input)
{
  return "\"" + json_escape(input) + "\"";
}
}  // namespace

class LocalReconstructionNode : public rclcpp::Node
{
public:
  LocalReconstructionNode()
    : Node("local_reconstruction")
  {
    depth_image_topic_ = declare_parameter<std::string>("depth_image_topic", "/camera/depth/image_raw");
    color_image_topic_ = declare_parameter<std::string>("color_image_topic", "/camera/color/image_raw");
    camera_info_topic_ = declare_parameter<std::string>("camera_info_topic", "/camera/depth/camera_info");
    cache_count_ = declare_parameter<int>("cache_count", 30);
    slop_ = declare_parameter<double>("slop", 0.12);
    tf_timeout_sec_ = declare_parameter<double>("tf_timeout_sec", 1.0);
    integration_bbox_margin_m_ = declare_parameter<double>("integration_bbox_margin_m", 0.02);
    min_integrated_frames_ = declare_parameter<int>("min_integrated_frames", 10);
    min_depth_m_ = declare_parameter<double>("min_depth_m", 0.0);
    enable_depth_preprocess_ = declare_parameter<bool>("enable_depth_preprocess", true);
    enable_bilateral_filter_ = declare_parameter<bool>("enable_bilateral_filter", true);
    bilateral_d_ = declare_parameter<int>("bilateral_d", 5);
    bilateral_sigma_depth_m_ = declare_parameter<double>("bilateral_sigma_depth_m", 0.02);
    bilateral_sigma_space_px_ = declare_parameter<double>("bilateral_sigma_space_px", 3.0);
    publish_debug_images_ = declare_parameter<bool>("publish_debug_images", false);
    publish_debug_bboxes_ = declare_parameter<bool>("publish_debug_bboxes", false);
    mesh_topic_ = declare_parameter<std::string>("mesh_topic", "/local_reconstruction_mesh");

    validate_node_parameters();

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    const auto sensor_qos = rclcpp::SensorDataQoS();
    depth_sub_ = create_subscription<Image>(
      depth_image_topic_, sensor_qos,
      std::bind(&LocalReconstructionNode::depth_callback, this, std::placeholders::_1));
    color_sub_ = create_subscription<Image>(
      color_image_topic_, sensor_qos,
      std::bind(&LocalReconstructionNode::color_callback, this, std::placeholders::_1));
    camera_info_sub_ = create_subscription<CameraInfo>(
      camera_info_topic_, sensor_qos,
      std::bind(&LocalReconstructionNode::camera_info_callback, this, std::placeholders::_1));

    const auto marker_qos = rclcpp::QoS(1).reliable().transient_local();
    mesh_pub_ = create_publisher<visualization_msgs::msg::Marker>(mesh_topic_, marker_qos);
    original_bbox_pub_ =
      create_publisher<visualization_msgs::msg::Marker>("/local_reconstruction/original_bbox", marker_qos);
    integration_bbox_pub_ =
      create_publisher<visualization_msgs::msg::Marker>("/local_reconstruction/integration_bbox", marker_qos);
    filtered_depth_pub_ =
      create_publisher<Image>("/local_reconstruction/filtered_depth", rclcpp::SensorDataQoS());
    integration_mask_pub_ =
      create_publisher<Image>("/local_reconstruction/integration_mask", rclcpp::SensorDataQoS());

    start_service_ = create_service<StartReconstruction>(
      "/start_reconstruction",
      std::bind(&LocalReconstructionNode::handle_start, this, std::placeholders::_1, std::placeholders::_2));
    stop_service_ = create_service<StopReconstruction>(
      "/stop_reconstruction",
      std::bind(&LocalReconstructionNode::handle_stop, this, std::placeholders::_1, std::placeholders::_2));

    RCLCPP_INFO(get_logger(), "local_reconstruction ready: depth=%s color=%s info=%s mesh=%s",
                depth_image_topic_.c_str(), color_image_topic_.c_str(), camera_info_topic_.c_str(),
                mesh_topic_.c_str());
  }

private:
  void validate_node_parameters() const
  {
    if (cache_count_ <= 0) {
      throw std::invalid_argument("cache_count must be greater than zero");
    }
    if (slop_ < 0.0) {
      throw std::invalid_argument("slop must be non-negative");
    }
    if (tf_timeout_sec_ <= 0.0) {
      throw std::invalid_argument("tf_timeout_sec must be greater than zero");
    }
    if (integration_bbox_margin_m_ < 0.0) {
      throw std::invalid_argument("integration_bbox_margin_m must be non-negative");
    }
    if (min_integrated_frames_ <= 0) {
      throw std::invalid_argument("min_integrated_frames must be greater than zero");
    }
    if (min_depth_m_ < 0.0) {
      throw std::invalid_argument("min_depth_m must be non-negative");
    }
    if (bilateral_d_ <= 0 || bilateral_d_ % 2 == 0) {
      throw std::invalid_argument("bilateral_d must be a positive odd integer");
    }
    if (bilateral_sigma_depth_m_ <= 0.0) {
      throw std::invalid_argument("bilateral_sigma_depth_m must be greater than zero");
    }
    if (bilateral_sigma_space_px_ <= 0.0) {
      throw std::invalid_argument("bilateral_sigma_space_px must be greater than zero");
    }
  }

  void depth_callback(const Image::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_depth_ = msg;
    if (session_.active) {
      ++session_.counters.received_frame_count;
    }
    depth_queue_.push_back(msg);
    trim_queue(depth_queue_);
    try_synchronize_locked();
  }

  void color_callback(const Image::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_color_ = msg;
    color_queue_.push_back(msg);
    trim_queue(color_queue_);
    try_synchronize_locked();
  }

  void camera_info_callback(const CameraInfo::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_camera_info_ = msg;
    camera_info_queue_.push_back(msg);
    trim_queue(camera_info_queue_);
    try_synchronize_locked();
  }

  template <class PtrT>
  void trim_queue(std::deque<PtrT>& queue)
  {
    while (static_cast<int>(queue.size()) > cache_count_) {
      queue.pop_front();
    }
  }

  template <class PtrT>
  int nearest_index(const std::deque<PtrT>& queue,
                    const builtin_interfaces::msg::Time& target_stamp) const
  {
    if (queue.empty()) {
      return -1;
    }
    int best = -1;
    double best_diff = std::numeric_limits<double>::max();
    const double target = stamp_seconds(target_stamp);
    for (std::size_t i = 0; i < queue.size(); ++i) {
      const double diff = std::abs(stamp_seconds(queue[i]->header.stamp) - target);
      if (diff < best_diff) {
        best = static_cast<int>(i);
        best_diff = diff;
      }
    }
    return best_diff <= slop_ ? best : -1;
  }

  template <class PtrT>
  void erase_through(std::deque<PtrT>& queue, int index)
  {
    for (int i = 0; i <= index && !queue.empty(); ++i) {
      queue.pop_front();
    }
  }

  void try_synchronize_locked()
  {
    while (!depth_queue_.empty()) {
      const auto depth = depth_queue_.front();
      const int color_index = nearest_index(color_queue_, depth->header.stamp);
      const int info_index = nearest_index(camera_info_queue_, depth->header.stamp);
      if (color_index < 0 || info_index < 0) {
        break;
      }

      const auto color = color_queue_[static_cast<std::size_t>(color_index)];
      const auto info = camera_info_queue_[static_cast<std::size_t>(info_index)];
      depth_queue_.pop_front();
      erase_through(color_queue_, color_index);
      erase_through(camera_info_queue_, info_index);

      process_synchronized_frame_locked(depth, color, info);
    }
  }

  void handle_start(const StartReconstruction::Request::SharedPtr request,
                    StartReconstruction::Response::SharedPtr response)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    response->success = false;

    std::string error;
    if (!validate_start_request(*request, error)) {
      response->message = error;
      return;
    }
    if (!validate_latest_inputs(*request, error)) {
      response->message = error;
      return;
    }

    AxisAlignedBox original_bbox_relative;
    if (!transform_bbox_to_relative(request->original_bbox, request->relative_frame, original_bbox_relative, error)) {
      response->message = error;
      return;
    }

    SessionState next;
    next.active = true;
    next.live = request->live;
    next.tracking_frame = request->tracking_frame;
    next.relative_frame = request->relative_frame;
    next.original_bbox = request->original_bbox;
    next.original_bbox_relative = original_bbox_relative;
    next.integration_bbox_margin_m = integration_bbox_margin_m_;
    next.integration_bbox_relative.min =
      original_bbox_relative.min - Eigen::Vector3d::Constant(integration_bbox_margin_m_);
    next.integration_bbox_relative.max =
      original_bbox_relative.max + Eigen::Vector3d::Constant(integration_bbox_margin_m_);
    next.voxel_length = request->tsdf_params.voxel_length;
    next.sdf_trunc = request->tsdf_params.sdf_trunc;
    next.depth_scale = request->rgbd_params.depth_scale;
    next.depth_trunc = request->rgbd_params.depth_trunc;
    next.convert_rgb_to_intensity = request->rgbd_params.convert_rgb_to_intensity;
    next.depth_encoding = latest_depth_->encoding;
    next.width = latest_depth_->width;
    next.height = latest_depth_->height;
    next.min_integrated_frames = min_integrated_frames_;
    next.min_depth_m = min_depth_m_;
    next.enable_depth_preprocess = enable_depth_preprocess_;
    next.enable_bilateral_filter = enable_bilateral_filter_;
    next.bilateral_d = bilateral_d_;
    next.bilateral_sigma_depth_m = bilateral_sigma_depth_m_;
    next.bilateral_sigma_space_px = bilateral_sigma_space_px_;
    next.intrinsic = std::make_unique<open3d::camera::PinholeCameraIntrinsic>(
      static_cast<int>(latest_camera_info_->width), static_cast<int>(latest_camera_info_->height),
      latest_camera_info_->k[0], latest_camera_info_->k[4], latest_camera_info_->k[2], latest_camera_info_->k[5]);
    next.tsdf_volume = std::make_unique<open3d::pipelines::integration::ScalableTSDFVolume>(
      request->tsdf_params.voxel_length, request->tsdf_params.sdf_trunc,
      open3d::pipelines::integration::TSDFVolumeColorType::RGB8);

    depth_queue_.clear();
    color_queue_.clear();
    camera_info_queue_.clear();
    session_ = std::move(next);

    publish_bbox_markers_locked();
    response->success = true;
    response->message = "local reconstruction started";
  }

  void handle_stop(const StopReconstruction::Request::SharedPtr request,
                   StopReconstruction::Response::SharedPtr response)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    response->success = false;
    response->mesh_filepath = request->mesh_filepath;
    response->mesh_frame = session_.relative_frame;
    response->integrated_frame_count = session_.counters.integrated_frame_count;
    response->vertex_count = 0;
    response->face_count = 0;

    if (!session_.active) {
      response->message = "no active reconstruction session";
      response->diagnostic = "StopReconstruction called before StartReconstruction";
      return;
    }
    if (request->mesh_filepath.empty()) {
      finish_stop_failure(*request, *response, "mesh_filepath is empty");
      return;
    }
    const std::filesystem::path mesh_path(request->mesh_filepath);
    if (!mesh_path.is_absolute()) {
      finish_stop_failure(*request, *response, "mesh_filepath must be absolute");
      return;
    }
    if (mesh_path.extension() != ".ply") {
      finish_stop_failure(*request, *response, "mesh_filepath must use .ply extension");
      return;
    }

    if (!session_.live) {
      integrate_offline_frames_locked();
    }
    response->integrated_frame_count = session_.counters.integrated_frame_count;

    if (session_.counters.integrated_frame_count < static_cast<uint32_t>(session_.min_integrated_frames)) {
      std::ostringstream msg;
      msg << "integrated_frame_count " << session_.counters.integrated_frame_count
          << " is below minimum " << session_.min_integrated_frames;
      finish_stop_failure(*request, *response, msg.str());
      return;
    }

    std::shared_ptr<open3d::geometry::TriangleMesh> mesh;
    try {
      mesh = session_.tsdf_volume->ExtractTriangleMesh();
    } catch (const std::exception& ex) {
      finish_stop_failure(*request, *response, std::string("TSDF mesh extraction failed: ") + ex.what());
      return;
    }
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
      finish_stop_failure(*request, *response, "extracted TSDF mesh is empty");
      return;
    }

    if (!postprocess_mesh_locked(mesh, request->normal_filters, request->min_num_faces, response->message)) {
      finish_stop_failure(*request, *response, response->message);
      return;
    }
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
      finish_stop_failure(*request, *response, "postprocessed mesh is empty");
      return;
    }

    try {
      if (!open3d::io::WriteTriangleMesh(request->mesh_filepath, *mesh)) {
        finish_stop_failure(*request, *response, "failed to write mesh file");
        return;
      }
    } catch (const std::exception& ex) {
      finish_stop_failure(*request, *response, std::string("failed to write mesh file: ") + ex.what());
      return;
    }

    response->vertex_count = static_cast<uint32_t>(mesh->vertices_.size());
    response->face_count = static_cast<uint32_t>(mesh->triangles_.size());
    response->integrated_frame_count = session_.counters.integrated_frame_count;
    response->mesh_frame = session_.relative_frame;
    response->message = "local reconstruction complete";
    response->diagnostic = build_diagnostic_locked();

    if (!write_json_locked(*request, *response, true)) {
      finish_stop_failure(*request, *response, "failed to write reconstruction JSON");
      return;
    }

    publish_mesh_marker_locked(*mesh);
    response->success = true;
    session_ = SessionState();
  }

  bool validate_start_request(const StartReconstruction::Request& request, std::string& error) const
  {
    if (session_.active) {
      error = "reconstruction session is already active";
      return false;
    }
    if (request.original_bbox.header.frame_id.empty()) {
      error = "original_bbox.header.frame_id is empty";
      return false;
    }
    if (stamp_is_zero(request.original_bbox.header.stamp)) {
      error = "original_bbox.header.stamp is zero";
      return false;
    }
    if (!finite_point(request.original_bbox.min) || !finite_point(request.original_bbox.max)) {
      error = "original_bbox contains non-finite values";
      return false;
    }
    if (request.original_bbox.min.x >= request.original_bbox.max.x ||
        request.original_bbox.min.y >= request.original_bbox.max.y ||
        request.original_bbox.min.z >= request.original_bbox.max.z) {
      error = "original_bbox min must be strictly less than max on every axis";
      return false;
    }
    if (request.tsdf_params.voxel_length <= 0.0F) {
      error = "voxel_length must be greater than zero";
      return false;
    }
    if (request.tsdf_params.sdf_trunc <= 0.0F) {
      error = "sdf_trunc must be greater than zero";
      return false;
    }
    if (request.rgbd_params.depth_scale <= 0.0F) {
      error = "depth_scale must be greater than zero";
      return false;
    }
    if (request.rgbd_params.depth_trunc <= 0.0F) {
      error = "depth_trunc must be greater than zero";
      return false;
    }
    if (request.tracking_frame.empty()) {
      error = "tracking_frame is empty";
      return false;
    }
    if (request.relative_frame.empty()) {
      error = "relative_frame is empty";
      return false;
    }
    return true;
  }

  bool validate_latest_inputs(const StartReconstruction::Request& request, std::string& error) const
  {
    if (!latest_camera_info_) {
      error = "CameraInfo has not been received";
      return false;
    }
    if (!latest_depth_) {
      error = "depth image has not been received";
      return false;
    }
    if (!latest_color_) {
      error = "RGB image has not been received";
      return false;
    }
    if (!valid_camera_info(*latest_camera_info_, error)) {
      return false;
    }
    if (latest_depth_->encoding != sensor_msgs::image_encodings::TYPE_16UC1) {
      error = "depth image encoding must be 16UC1";
      return false;
    }
    if (latest_depth_->width != latest_camera_info_->width || latest_depth_->height != latest_camera_info_->height) {
      error = "depth image size does not match CameraInfo";
      return false;
    }
    if (latest_color_->width != latest_depth_->width || latest_color_->height != latest_depth_->height) {
      error = "RGB image size does not match depth image";
      return false;
    }
    if (!is_rgb_encoding(latest_color_->encoding)) {
      error = "RGB image encoding must be rgb8 or bgr8";
      return false;
    }
    if (latest_camera_info_->header.frame_id.empty()) {
      error = "CameraInfo header.frame_id is empty";
      return false;
    }
    if (latest_depth_->header.frame_id.empty()) {
      error = "depth image header.frame_id is empty";
      return false;
    }
    if (latest_color_->header.frame_id.empty()) {
      error = "RGB image header.frame_id is empty";
      return false;
    }
    if (latest_camera_info_->header.frame_id != request.tracking_frame ||
        latest_depth_->header.frame_id != request.tracking_frame) {
      error = "depth image and CameraInfo frame_id must match tracking_frame";
      return false;
    }
    if (latest_depth_->data.size() < latest_depth_->step * latest_depth_->height) {
      error = "depth image data is shorter than step * height";
      return false;
    }
    if (latest_color_->data.size() < latest_color_->step * latest_color_->height) {
      error = "RGB image data is shorter than step * height";
      return false;
    }
    return true;
  }

  bool valid_camera_info(const CameraInfo& info, std::string& error) const
  {
    if (info.width == 0 || info.height == 0) {
      error = "CameraInfo width/height must be greater than zero";
      return false;
    }
    if (!std::isfinite(info.k[0]) || info.k[0] <= 0.0 ||
        !std::isfinite(info.k[4]) || info.k[4] <= 0.0) {
      error = "CameraInfo K[0]/K[4] must be finite positive focal lengths";
      return false;
    }
    if (!std::isfinite(info.k[2]) || !std::isfinite(info.k[5])) {
      error = "CameraInfo K[2]/K[5] must be finite principal points";
      return false;
    }
    return true;
  }

  bool transform_bbox_to_relative(const BBox3D& bbox,
                                  const std::string& relative_frame,
                                  AxisAlignedBox& output,
                                  std::string& error) const
  {
    std::vector<geometry_msgs::msg::Point> transformed;
    transformed.reserve(8);
    try {
      const auto transform = tf_buffer_->lookupTransform(
        relative_frame, bbox.header.frame_id, bbox.header.stamp,
        rclcpp::Duration::from_seconds(tf_timeout_sec_));
      for (const auto& corner : make_corners(bbox.min, bbox.max)) {
        geometry_msgs::msg::PointStamped in;
        geometry_msgs::msg::PointStamped out;
        in.header = bbox.header;
        in.point = corner;
        tf2::doTransform(in, out, transform);
        transformed.push_back(out.point);
      }
    } catch (const std::exception& ex) {
      error = std::string("original_bbox transform failed: ") + ex.what();
      return false;
    }

    output.min = Eigen::Vector3d(std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::max());
    output.max = Eigen::Vector3d(std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::lowest());
    for (const auto& point : transformed) {
      output.min.x() = std::min(output.min.x(), point.x);
      output.min.y() = std::min(output.min.y(), point.y);
      output.min.z() = std::min(output.min.z(), point.z);
      output.max.x() = std::max(output.max.x(), point.x);
      output.max.y() = std::max(output.max.y(), point.y);
      output.max.z() = std::max(output.max.z(), point.z);
    }
    return true;
  }

  void process_synchronized_frame_locked(const Image::ConstSharedPtr& depth,
                                         const Image::ConstSharedPtr& color,
                                         const CameraInfo::ConstSharedPtr& info)
  {
    if (!session_.active) {
      return;
    }
    ++session_.counters.synchronized_frame_count;

    std::string error;
    if (!validate_frame_against_session(*depth, *color, *info, error)) {
      ++session_.counters.dropped_by_encoding_or_size;
      session_.counters.last_drop_reason = error;
      return;
    }

    Eigen::Matrix4d camera_pose_relative;
    if (!lookup_camera_pose(*depth, camera_pose_relative, error)) {
      ++session_.counters.dropped_by_tf;
      session_.counters.last_drop_reason = error;
      return;
    }

    cv::Mat depth_image;
    cv::Mat color_rgb;
    if (!copy_depth_image(*depth, depth_image, error) || !copy_color_image_rgb(*color, color_rgb, error)) {
      ++session_.counters.dropped_by_encoding_or_size;
      session_.counters.last_drop_reason = error;
      return;
    }

    cv::Mat processed_depth;
    cv::Mat integration_mask;
    if (!prepare_depth_for_integration(depth_image, camera_pose_relative, processed_depth, integration_mask, error)) {
      ++session_.counters.dropped_by_invalid_depth;
      session_.counters.last_drop_reason = error;
      return;
    }

    if (publish_debug_images_) {
      publish_debug_images_locked(*depth, processed_depth, integration_mask);
    }

    const Eigen::Matrix4d extrinsic = camera_pose_relative.inverse();
    if (session_.live) {
      if (!integrate_rgbd_locked(color_rgb, processed_depth, extrinsic, error)) {
        ++session_.counters.dropped_by_invalid_depth;
        session_.counters.last_drop_reason = error;
      }
    } else {
      OfflineFrame frame;
      frame.color_rgb = color_rgb;
      frame.depth = processed_depth;
      frame.extrinsic = extrinsic;
      session_.offline_frames.push_back(std::move(frame));
    }
  }

  bool validate_frame_against_session(const Image& depth,
                                      const Image& color,
                                      const CameraInfo& info,
                                      std::string& error) const
  {
    if (stamp_is_zero(depth.header.stamp)) {
      error = "depth image stamp is zero";
      return false;
    }
    if (depth.encoding != sensor_msgs::image_encodings::TYPE_16UC1) {
      error = "depth image encoding changed from 16UC1";
      return false;
    }
    if (!is_rgb_encoding(color.encoding)) {
      error = "RGB image encoding changed from rgb8/bgr8";
      return false;
    }
    if (depth.width != session_.width || depth.height != session_.height ||
        color.width != session_.width || color.height != session_.height ||
        info.width != session_.width || info.height != session_.height) {
      error = "synchronized RGB-D/CameraInfo size does not match session contract";
      return false;
    }
    if (depth.header.frame_id != session_.tracking_frame ||
        info.header.frame_id != session_.tracking_frame) {
      error = "synchronized depth/CameraInfo frame_id does not match tracking_frame";
      return false;
    }
    if (depth.data.size() < depth.step * depth.height ||
        color.data.size() < color.step * color.height) {
      error = "synchronized image data is shorter than step * height";
      return false;
    }
    return true;
  }

  bool lookup_camera_pose(const Image& depth, Eigen::Matrix4d& camera_pose_relative, std::string& error) const
  {
    try {
      const auto transform = tf_buffer_->lookupTransform(
        session_.relative_frame, session_.tracking_frame, depth.header.stamp,
        rclcpp::Duration::from_seconds(tf_timeout_sec_));
      camera_pose_relative = tf2::transformToEigen(transform).matrix();
    } catch (const std::exception& ex) {
      error = std::string("TF lookup failed at depth stamp: ") + ex.what();
      return false;
    }
    return true;
  }

  bool is_rgb_encoding(const std::string& encoding) const
  {
    return encoding == sensor_msgs::image_encodings::RGB8 ||
           encoding == sensor_msgs::image_encodings::BGR8;
  }

  bool copy_depth_image(const Image& image, cv::Mat& depth, std::string& error) const
  {
    if (image.step < image.width * sizeof(uint16_t)) {
      error = "depth image step is smaller than width * sizeof(uint16_t)";
      return false;
    }
    cv::Mat source(static_cast<int>(image.height), static_cast<int>(image.width), CV_16UC1,
                   const_cast<uint8_t*>(image.data.data()), image.step);
    depth = source.clone();
    return true;
  }

  bool copy_color_image_rgb(const Image& image, cv::Mat& color_rgb, std::string& error) const
  {
    if (image.step < image.width * 3U) {
      error = "RGB image step is smaller than width * 3";
      return false;
    }
    cv::Mat source(static_cast<int>(image.height), static_cast<int>(image.width), CV_8UC3,
                   const_cast<uint8_t*>(image.data.data()), image.step);
    if (image.encoding == sensor_msgs::image_encodings::RGB8) {
      color_rgb = source.clone();
    } else if (image.encoding == sensor_msgs::image_encodings::BGR8) {
      cv::cvtColor(source, color_rgb, cv::COLOR_BGR2RGB);
    } else {
      error = "RGB image encoding must be rgb8 or bgr8";
      return false;
    }
    return true;
  }

  bool prepare_depth_for_integration(const cv::Mat& input_depth,
                                     const Eigen::Matrix4d& camera_pose_relative,
                                     cv::Mat& processed_depth,
                                     cv::Mat& integration_mask,
                                     std::string& error) const
  {
    if (input_depth.empty() || input_depth.type() != CV_16UC1) {
      error = "depth image is empty or not CV_16UC1";
      return false;
    }

    cv::Mat cleaned = clean_depth(input_depth);
    const int valid_count = cv::countNonZero(cleaned);
    if (valid_count == 0) {
      error = "depth image contains no valid depth values";
      return false;
    }

    if (!session_.enable_depth_preprocess) {
      processed_depth = cleaned;
      integration_mask = cv::Mat(cleaned.rows, cleaned.cols, CV_8UC1, cv::Scalar(255));
      return true;
    }

    integration_mask = build_integration_mask(cleaned, camera_pose_relative);
    if (cv::countNonZero(integration_mask) == 0) {
      error = "integration bbox contains no valid depth pixels";
      return false;
    }

    if (session_.enable_bilateral_filter) {
      processed_depth = mask_aware_bilateral(cleaned, integration_mask);
    } else {
      processed_depth = cleaned.clone();
    }
    processed_depth.setTo(0, integration_mask == 0);
    if (cv::countNonZero(processed_depth) == 0) {
      error = "filtered depth contains no valid depth values inside integration bbox";
      return false;
    }
    return true;
  }

  cv::Mat clean_depth(const cv::Mat& input_depth) const
  {
    cv::Mat cleaned(input_depth.rows, input_depth.cols, CV_16UC1, cv::Scalar(0));
    for (int y = 0; y < input_depth.rows; ++y) {
      const auto* src = input_depth.ptr<uint16_t>(y);
      auto* dst = cleaned.ptr<uint16_t>(y);
      for (int x = 0; x < input_depth.cols; ++x) {
        const uint16_t raw = src[x];
        if (raw == 0U) {
          dst[x] = 0U;
          continue;
        }
        const double depth_m = static_cast<double>(raw) / static_cast<double>(session_.depth_scale);
        if (depth_m > static_cast<double>(session_.depth_trunc) ||
            (session_.min_depth_m > 0.0 && depth_m < session_.min_depth_m)) {
          dst[x] = 0U;
          continue;
        }
        dst[x] = raw;
      }
    }
    return cleaned;
  }

  cv::Mat build_integration_mask(const cv::Mat& depth, const Eigen::Matrix4d& camera_pose_relative) const
  {
    cv::Mat mask(depth.rows, depth.cols, CV_8UC1, cv::Scalar(0));
    const double fx = session_.intrinsic->GetFocalLength().first;
    const double fy = session_.intrinsic->GetFocalLength().second;
    const double cx = session_.intrinsic->GetPrincipalPoint().first;
    const double cy = session_.intrinsic->GetPrincipalPoint().second;

    for (int v = 0; v < depth.rows; ++v) {
      const auto* depth_row = depth.ptr<uint16_t>(v);
      auto* mask_row = mask.ptr<uint8_t>(v);
      for (int u = 0; u < depth.cols; ++u) {
        const uint16_t raw = depth_row[u];
        if (raw == 0U) {
          continue;
        }
        const double z = static_cast<double>(raw) / static_cast<double>(session_.depth_scale);
        const double x = (static_cast<double>(u) - cx) * z / fx;
        const double y = (static_cast<double>(v) - cy) * z / fy;
        const Eigen::Vector4d camera_point(x, y, z, 1.0);
        const Eigen::Vector4d relative_point_h = camera_pose_relative * camera_point;
        const Eigen::Vector3d relative_point = relative_point_h.head<3>();
        if (contains(session_.integration_bbox_relative, relative_point)) {
          mask_row[u] = 255U;
        }
      }
    }
    return mask;
  }

  cv::Mat mask_aware_bilateral(const cv::Mat& depth, const cv::Mat& mask) const
  {
    cv::Mat filtered(depth.rows, depth.cols, CV_16UC1, cv::Scalar(0));
    const int radius = session_.bilateral_d / 2;
    const double sigma_depth2 = 2.0 * session_.bilateral_sigma_depth_m * session_.bilateral_sigma_depth_m;
    const double sigma_space2 = 2.0 * session_.bilateral_sigma_space_px * session_.bilateral_sigma_space_px;

    for (int y = 0; y < depth.rows; ++y) {
      const auto* depth_row = depth.ptr<uint16_t>(y);
      const auto* mask_row = mask.ptr<uint8_t>(y);
      auto* out_row = filtered.ptr<uint16_t>(y);
      for (int x = 0; x < depth.cols; ++x) {
        const uint16_t center_raw = depth_row[x];
        if (center_raw == 0U || mask_row[x] == 0U) {
          out_row[x] = 0U;
          continue;
        }

        const double center_m = static_cast<double>(center_raw) / static_cast<double>(session_.depth_scale);
        double weight_sum = 0.0;
        double depth_sum = 0.0;
        for (int yy = std::max(0, y - radius); yy <= std::min(depth.rows - 1, y + radius); ++yy) {
          const auto* neighbor_depth_row = depth.ptr<uint16_t>(yy);
          const auto* neighbor_mask_row = mask.ptr<uint8_t>(yy);
          for (int xx = std::max(0, x - radius); xx <= std::min(depth.cols - 1, x + radius); ++xx) {
            const uint16_t neighbor_raw = neighbor_depth_row[xx];
            if (neighbor_raw == 0U || neighbor_mask_row[xx] == 0U) {
              continue;
            }
            const double neighbor_m =
              static_cast<double>(neighbor_raw) / static_cast<double>(session_.depth_scale);
            const double depth_delta = neighbor_m - center_m;
            const double dx = static_cast<double>(xx - x);
            const double dy = static_cast<double>(yy - y);
            const double space2 = dx * dx + dy * dy;
            const double weight = std::exp(-(depth_delta * depth_delta) / sigma_depth2 - space2 / sigma_space2);
            weight_sum += weight;
            depth_sum += weight * neighbor_m;
          }
        }

        if (weight_sum <= std::numeric_limits<double>::epsilon()) {
          out_row[x] = center_raw;
        } else {
          const double filtered_m = depth_sum / weight_sum;
          const double scaled = filtered_m * static_cast<double>(session_.depth_scale);
          out_row[x] = static_cast<uint16_t>(
            std::clamp(std::llround(scaled), 0LL, static_cast<long long>(std::numeric_limits<uint16_t>::max())));
        }
      }
    }
    return filtered;
  }

  bool integrate_rgbd_locked(const cv::Mat& color_rgb,
                             const cv::Mat& depth,
                             const Eigen::Matrix4d& extrinsic,
                             std::string& error)
  {
    try {
      auto color_image = make_open3d_image(color_rgb, 3, 1);
      auto depth_image = make_open3d_image(depth, 1, 2);
      auto rgbd = open3d::geometry::RGBDImage::CreateFromColorAndDepth(
        color_image, depth_image, session_.depth_scale, session_.depth_trunc, session_.convert_rgb_to_intensity);
      session_.tsdf_volume->Integrate(*rgbd, *session_.intrinsic, extrinsic);
      ++session_.counters.integrated_frame_count;
    } catch (const std::exception& ex) {
      error = std::string("Open3D integration failed: ") + ex.what();
      return false;
    }
    return true;
  }

  open3d::geometry::Image make_open3d_image(const cv::Mat& mat, int channels, int bytes_per_channel) const
  {
    open3d::geometry::Image image;
    image.Prepare(mat.cols, mat.rows, channels, bytes_per_channel);
    const int bytes_per_row = mat.cols * channels * bytes_per_channel;
    for (int row = 0; row < mat.rows; ++row) {
      std::memcpy(image.data_.data() + static_cast<std::size_t>(row * bytes_per_row),
                  mat.ptr(row),
                  static_cast<std::size_t>(bytes_per_row));
    }
    return image;
  }

  void integrate_offline_frames_locked()
  {
    for (const auto& frame : session_.offline_frames) {
      std::string error;
      if (!integrate_rgbd_locked(frame.color_rgb, frame.depth, frame.extrinsic, error)) {
        ++session_.counters.dropped_by_invalid_depth;
        session_.counters.last_drop_reason = error;
      }
    }
    session_.offline_frames.clear();
  }

  bool postprocess_mesh_locked(std::shared_ptr<open3d::geometry::TriangleMesh>& mesh,
                               const std::vector<NormalFilterParams>& normal_filters,
                               uint32_t min_num_faces,
                               std::string& error)
  {
    try {
      const open3d::geometry::AxisAlignedBoundingBox crop_box(
        session_.original_bbox_relative.min, session_.original_bbox_relative.max);
      mesh = mesh->Crop(crop_box);
      if (!mesh || mesh->triangles_.empty()) {
        error = "mesh crop removed all triangles";
        return false;
      }

      if (!normal_filters.empty()) {
        if (!apply_normal_filters(*mesh, normal_filters, error)) {
          return false;
        }
      }
      if (min_num_faces > 0U) {
        apply_connected_component_filter(*mesh, min_num_faces);
      }
      mesh->RemoveUnreferencedVertices();
      mesh->ComputeTriangleNormals();
      mesh->ComputeVertexNormals();
      mesh->OrientTriangles();
    } catch (const std::exception& ex) {
      error = std::string("mesh postprocessing failed: ") + ex.what();
      return false;
    }
    return true;
  }

  bool apply_normal_filters(open3d::geometry::TriangleMesh& mesh,
                            const std::vector<NormalFilterParams>& normal_filters,
                            std::string& error) const
  {
    mesh.ComputeTriangleNormals();
    std::vector<bool> remove(mesh.triangles_.size(), false);
    for (const auto& filter : normal_filters) {
      if (!finite_vector(filter.normal_direction)) {
        error = "normal filter direction contains non-finite values";
        return false;
      }
      Eigen::Vector3d direction(filter.normal_direction.x, filter.normal_direction.y, filter.normal_direction.z);
      const double norm = direction.norm();
      if (norm <= std::numeric_limits<double>::epsilon()) {
        error = "normal filter direction must be non-zero";
        return false;
      }
      if (!std::isfinite(filter.angle) || filter.angle <= 0.0F || filter.angle > 180.0F) {
        error = "normal filter angle must be in (0, 180]";
        return false;
      }
      direction.normalize();
      constexpr double kPi = 3.14159265358979323846;
      const double min_dot = std::cos(static_cast<double>(filter.angle) * kPi / 180.0);
      for (std::size_t i = 0; i < mesh.triangle_normals_.size(); ++i) {
        if (mesh.triangle_normals_[i].dot(direction) < min_dot) {
          remove[i] = true;
        }
      }
    }
    mesh.RemoveTrianglesByMask(remove);
    return true;
  }

  void apply_connected_component_filter(open3d::geometry::TriangleMesh& mesh, uint32_t min_num_faces) const
  {
    std::vector<int> triangle_clusters;
    std::vector<size_t> cluster_n_triangles;
    std::vector<double> cluster_area;
    std::tie(triangle_clusters, cluster_n_triangles, cluster_area) = mesh.ClusterConnectedTriangles();
    (void)cluster_area;

    std::vector<bool> remove(mesh.triangles_.size(), false);
    for (std::size_t i = 0; i < triangle_clusters.size(); ++i) {
      const int cluster = triangle_clusters[i];
      if (cluster >= 0 &&
          cluster_n_triangles[static_cast<std::size_t>(cluster)] < static_cast<size_t>(min_num_faces)) {
        remove[i] = true;
      }
    }
    mesh.RemoveTrianglesByMask(remove);
  }

  void finish_stop_failure(const StopReconstruction::Request& request,
                           StopReconstruction::Response& response,
                           const std::string& message)
  {
    response.success = false;
    response.message = message;
    response.mesh_filepath = request.mesh_filepath;
    response.mesh_frame = session_.relative_frame;
    response.integrated_frame_count = session_.counters.integrated_frame_count;
    response.diagnostic = build_diagnostic_locked();
    if (!request.mesh_filepath.empty() && std::filesystem::path(request.mesh_filepath).is_absolute()) {
      write_json_locked(request, response, false);
    }
    session_ = SessionState();
  }

  std::string build_diagnostic_locked() const
  {
    std::ostringstream out;
    out << "received=" << session_.counters.received_frame_count
        << ", synchronized=" << session_.counters.synchronized_frame_count
        << ", integrated=" << session_.counters.integrated_frame_count
        << ", dropped_by_tf=" << session_.counters.dropped_by_tf
        << ", dropped_by_encoding_or_size=" << session_.counters.dropped_by_encoding_or_size
        << ", dropped_by_invalid_depth=" << session_.counters.dropped_by_invalid_depth;
    if (!session_.counters.last_drop_reason.empty()) {
      out << ", last_drop_reason=" << session_.counters.last_drop_reason;
    }
    return out.str();
  }

  bool write_json_locked(const StopReconstruction::Request& request,
                         const StopReconstruction::Response& response,
                         bool success) const
  {
    const std::filesystem::path json_path = std::filesystem::path(request.mesh_filepath).string() + ".json";
    std::ofstream out(json_path);
    if (!out) {
      return false;
    }
    out << std::fixed << std::setprecision(9);
    out << "{\n";
    out << "  \"success\": " << (success ? "true" : "false") << ",\n";
    out << "  \"message\": " << quote(response.message) << ",\n";
    out << "  \"diagnostic\": " << quote(response.diagnostic) << ",\n";
    out << "  \"mesh_filepath\": " << quote(response.mesh_filepath) << ",\n";
    out << "  \"mesh_frame\": " << quote(response.mesh_frame) << ",\n";
    out << "  \"vertex_count\": " << response.vertex_count << ",\n";
    out << "  \"face_count\": " << response.face_count << ",\n";
    out << "  \"integrated_frame_count\": " << response.integrated_frame_count << ",\n";
    out << "  \"received_frame_count\": " << session_.counters.received_frame_count << ",\n";
    out << "  \"synchronized_frame_count\": " << session_.counters.synchronized_frame_count << ",\n";
    out << "  \"dropped_frame_counts\": {\n";
    out << "    \"tf\": " << session_.counters.dropped_by_tf << ",\n";
    out << "    \"encoding_or_size\": " << session_.counters.dropped_by_encoding_or_size << ",\n";
    out << "    \"invalid_depth\": " << session_.counters.dropped_by_invalid_depth << "\n";
    out << "  },\n";
    out << "  \"tracking_frame\": " << quote(session_.tracking_frame) << ",\n";
    out << "  \"relative_frame\": " << quote(session_.relative_frame) << ",\n";
    out << "  \"original_bbox\": " << bbox_json(session_.original_bbox) << ",\n";
    out << "  \"original_bbox_relative\": " << bbox_json(session_.original_bbox_relative) << ",\n";
    out << "  \"integration_bbox_relative\": " << bbox_json(session_.integration_bbox_relative) << ",\n";
    out << "  \"integration_bbox_margin_m\": " << session_.integration_bbox_margin_m << ",\n";
    out << "  \"voxel_length\": " << session_.voxel_length << ",\n";
    out << "  \"sdf_trunc\": " << session_.sdf_trunc << ",\n";
    out << "  \"depth_scale\": " << session_.depth_scale << ",\n";
    out << "  \"depth_trunc\": " << session_.depth_trunc << ",\n";
    out << "  \"min_depth_m\": " << session_.min_depth_m << ",\n";
    out << "  \"bilateral_enabled\": " << (session_.enable_bilateral_filter ? "true" : "false") << ",\n";
    out << "  \"bilateral_d\": " << session_.bilateral_d << ",\n";
    out << "  \"bilateral_sigma_depth_m\": " << session_.bilateral_sigma_depth_m << ",\n";
    out << "  \"bilateral_sigma_space_px\": " << session_.bilateral_sigma_space_px << ",\n";
    out << "  \"depth_encoding\": " << quote(session_.depth_encoding) << ",\n";
    out << "  \"camera_info_topic\": " << quote(camera_info_topic_) << ",\n";
    out << "  \"depth_image_topic\": " << quote(depth_image_topic_) << ",\n";
    out << "  \"color_image_topic\": " << quote(color_image_topic_) << "\n";
    out << "}\n";
    return static_cast<bool>(out);
  }

  std::string bbox_json(const BBox3D& bbox) const
  {
    std::ostringstream out;
    out << std::fixed << std::setprecision(9);
    out << "{";
    out << "\"header\":{\"frame_id\":" << quote(bbox.header.frame_id)
        << ",\"stamp\":{\"sec\":" << bbox.header.stamp.sec
        << ",\"nanosec\":" << bbox.header.stamp.nanosec << "}},";
    out << "\"min\":{\"x\":" << bbox.min.x << ",\"y\":" << bbox.min.y << ",\"z\":" << bbox.min.z << "},";
    out << "\"max\":{\"x\":" << bbox.max.x << ",\"y\":" << bbox.max.y << ",\"z\":" << bbox.max.z << "}";
    out << "}";
    return out.str();
  }

  std::string bbox_json(const AxisAlignedBox& bbox) const
  {
    std::ostringstream out;
    out << std::fixed << std::setprecision(9);
    out << "{";
    out << "\"min\":{\"x\":" << bbox.min.x() << ",\"y\":" << bbox.min.y() << ",\"z\":" << bbox.min.z() << "},";
    out << "\"max\":{\"x\":" << bbox.max.x() << ",\"y\":" << bbox.max.y() << ",\"z\":" << bbox.max.z() << "}";
    out << "}";
    return out.str();
  }

  void publish_debug_images_locked(const Image& source_depth,
                                   const cv::Mat& filtered_depth,
                                   const cv::Mat& integration_mask)
  {
    Image filtered_msg;
    filtered_msg.header = source_depth.header;
    filtered_msg.height = static_cast<uint32_t>(filtered_depth.rows);
    filtered_msg.width = static_cast<uint32_t>(filtered_depth.cols);
    filtered_msg.encoding = sensor_msgs::image_encodings::TYPE_16UC1;
    filtered_msg.is_bigendian = source_depth.is_bigendian;
    filtered_msg.step = static_cast<uint32_t>(filtered_depth.cols * sizeof(uint16_t));
    filtered_msg.data.resize(static_cast<std::size_t>(filtered_msg.step * filtered_msg.height));
    for (int row = 0; row < filtered_depth.rows; ++row) {
      std::memcpy(filtered_msg.data.data() + static_cast<std::size_t>(row * filtered_msg.step),
                  filtered_depth.ptr(row),
                  static_cast<std::size_t>(filtered_msg.step));
    }
    filtered_depth_pub_->publish(filtered_msg);

    Image mask_msg;
    mask_msg.header = source_depth.header;
    mask_msg.height = static_cast<uint32_t>(integration_mask.rows);
    mask_msg.width = static_cast<uint32_t>(integration_mask.cols);
    mask_msg.encoding = sensor_msgs::image_encodings::MONO8;
    mask_msg.is_bigendian = 0;
    mask_msg.step = static_cast<uint32_t>(integration_mask.cols);
    mask_msg.data.resize(static_cast<std::size_t>(mask_msg.step * mask_msg.height));
    for (int row = 0; row < integration_mask.rows; ++row) {
      std::memcpy(mask_msg.data.data() + static_cast<std::size_t>(row * mask_msg.step),
                  integration_mask.ptr(row),
                  static_cast<std::size_t>(mask_msg.step));
    }
    integration_mask_pub_->publish(mask_msg);
  }

  void publish_bbox_markers_locked()
  {
    if (!publish_debug_bboxes_) {
      return;
    }
    original_bbox_pub_->publish(make_bbox_marker(
      session_.original_bbox_relative, session_.relative_frame, "original_bbox", 1, make_color(0.0F, 0.8F, 0.2F, 0.22F)));
    integration_bbox_pub_->publish(make_bbox_marker(
      session_.integration_bbox_relative, session_.relative_frame, "integration_bbox", 2, make_color(0.2F, 0.4F, 1.0F, 0.14F)));
  }

  visualization_msgs::msg::Marker make_bbox_marker(const AxisAlignedBox& bbox,
                                                   const std::string& frame,
                                                   const std::string& ns,
                                                   int id,
                                                   const std_msgs::msg::ColorRGBA& color) const
  {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = frame;
    marker.header.stamp = now();
    marker.ns = ns;
    marker.id = id;
    marker.type = visualization_msgs::msg::Marker::CUBE;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.position.x = (bbox.min.x() + bbox.max.x()) * 0.5;
    marker.pose.position.y = (bbox.min.y() + bbox.max.y()) * 0.5;
    marker.pose.position.z = (bbox.min.z() + bbox.max.z()) * 0.5;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = bbox.max.x() - bbox.min.x();
    marker.scale.y = bbox.max.y() - bbox.min.y();
    marker.scale.z = bbox.max.z() - bbox.min.z();
    marker.color = color;
    marker.frame_locked = true;
    return marker;
  }

  void publish_mesh_marker_locked(const open3d::geometry::TriangleMesh& mesh)
  {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = session_.relative_frame;
    marker.header.stamp = now();
    marker.ns = "local_reconstruction_mesh";
    marker.id = 1;
    marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = 1.0;
    marker.scale.y = 1.0;
    marker.scale.z = 1.0;
    marker.color = make_color(0.76F, 0.78F, 0.82F, 1.0F);
    marker.frame_locked = true;
    marker.points.reserve(mesh.triangles_.size() * 3);
    for (const auto& triangle : mesh.triangles_) {
      for (int i = 0; i < 3; ++i) {
        const auto& vertex = mesh.vertices_[static_cast<std::size_t>(triangle(i))];
        geometry_msgs::msg::Point point;
        point.x = vertex.x();
        point.y = vertex.y();
        point.z = vertex.z();
        marker.points.push_back(point);
      }
    }
    mesh_pub_->publish(marker);
  }

  std::string depth_image_topic_;
  std::string color_image_topic_;
  std::string camera_info_topic_;
  int cache_count_{ 30 };
  double slop_{ 0.12 };
  double tf_timeout_sec_{ 1.0 };
  double integration_bbox_margin_m_{ 0.02 };
  int min_integrated_frames_{ 10 };
  double min_depth_m_{ 0.0 };
  bool enable_depth_preprocess_{ true };
  bool enable_bilateral_filter_{ true };
  int bilateral_d_{ 5 };
  double bilateral_sigma_depth_m_{ 0.02 };
  double bilateral_sigma_space_px_{ 3.0 };
  bool publish_debug_images_{ false };
  bool publish_debug_bboxes_{ false };
  std::string mesh_topic_;

  mutable std::mutex mutex_;
  Image::ConstSharedPtr latest_depth_;
  Image::ConstSharedPtr latest_color_;
  CameraInfo::ConstSharedPtr latest_camera_info_;
  std::deque<Image::ConstSharedPtr> depth_queue_;
  std::deque<Image::ConstSharedPtr> color_queue_;
  std::deque<CameraInfo::ConstSharedPtr> camera_info_queue_;
  SessionState session_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<Image>::SharedPtr color_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr camera_info_sub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr mesh_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr original_bbox_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr integration_bbox_pub_;
  rclcpp::Publisher<Image>::SharedPtr filtered_depth_pub_;
  rclcpp::Publisher<Image>::SharedPtr integration_mask_pub_;
  rclcpp::Service<StartReconstruction>::SharedPtr start_service_;
  rclcpp::Service<StopReconstruction>::SharedPtr stop_service_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LocalReconstructionNode>());
  rclcpp::shutdown();
  return 0;
}
