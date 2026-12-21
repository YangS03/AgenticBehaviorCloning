// Narrow conversions into the existing strict command schema. No solver, force or integration here.
export function tcpAdapter(robot) {
  return {tools:['translate','rotate',...(robot.gripper?.fingers?.length?['gripper']:[])], centre:'TCP origin',
    command:pose => ({name:'tcp_target', payload:{instance:robot.instance, ...(robot.tcp&&robot.tcp!=='default'?{tcp:robot.tcp}:{}), position:pose.slice(0,3), quaternion:pose.slice(3)}})};
}
export function rigidAdapter(body) {
  return {tools:['translate','rotate'], centre:'Rigid-body pose origin (anchor of the spring)',
    command:pose => ({name:'rigid_drag', payload:{body:body.name, position:pose.slice(0,3), quaternion:pose.slice(3)}})};
}
export function regionAdapter(region, steps) {
  return {tools:region.fixed?[]:['translate'], centre:'Region center when the constraint was created',
    command:pose => {
      const count = steps(); if (!Number.isInteger(count) || count < 1 || count > 10000) throw Error('Move time must be 1–10000 control steps');
      return {name:'move_particles', payload:{entity:region.entity, set:region.name, position:pose.slice(0,3), quaternion:pose.slice(3), steps:count}};
    }};
}
export function staticAdapter(entity) {
  return {tools:['translate'], centre:'Origin of the static object',
    command:pose=>({name:'static_position',payload:{entity:entity.name,position:pose.slice(0,3)}})};
}
export const inspectAdapter = {tools:[], centre:'Read-only', command:() => {throw Error('The entity declares no editable target');}};
